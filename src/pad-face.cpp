// SPDX-License-Identifier: MIT
// pad-face: quick face unlock. GStreamer (libcamerasrc) -> 160x120 average on the GPU -> YuNet -> SFace.
//   pad-face verify            exit 0 when the person in front of the camera is PAM_USER (run by pam_exec, as root)
//   pad-face enroll [n]        add n views of the person in front of the camera
//   pad-face import FILES...   add faces from pictures
//   pad-face watch [seconds]   print what each frame gives, unlock nothing
//   pad-face embed FILE        print the face vector of a picture (for tests)
//   pad-face strangers FILE    compare the enrolled faces with raw float32 vectors of other people
// There is no liveness check: a good photo of the owner can pass.
#include <glob.h>
#include <gst/app/gstappsink.h>
#include <gst/gst.h>
#include <onnxruntime_cxx_api.h>
#include <pwd.h>
#include <sys/stat.h>
#include <syslog.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <future>
#include <map>
#include <memory>
#include <string>
#include <vector>
using namespace std;

using Clock = chrono::steady_clock;
static const auto T0 = Clock::now();
static double now() { return chrono::duration<double>(Clock::now() - T0).count(); }
[[noreturn]] static void die(const char* f, ...) {
  va_list a; va_start(a, f); char b[512]; vsnprintf(b, sizeof b, f, a); va_end(a);
  fprintf(stderr, "pad-face: %s\n", b); syslog(LOG_ERR, "%s", b);
  fflush(nullptr); _exit(2);
}

static map<string, string> conf = {
    {"camera", ""}, {"models", "/usr/local/share/pad-face"}, {"store", "/var/lib/pad-face"},
    {"scale", "gpu"}, {"threads", "2"}, {"timeout", "4"}, {"threshold", "0.45"}, {"threshold2", "0.38"}};
static void readConf() {
  const char* p = getenv("PAD_FACE_CONF");
  ifstream f(p && geteuid() ? p : "/etc/pad-face.conf");
  for (string l; getline(f, l);) {
    auto e = l.find('=');
    if (l.empty() || l[0] == '#' || e == string::npos) continue;
    conf[l.substr(0, e)] = l.substr(e + 1);
  }
}
static double num(const char* k) { return atof(conf[k].c_str()); }

// ---- pictures ----
struct Img { int w = 0, h = 0; vector<uint8_t> px; };  // 4 bytes per pixel, R G B first
struct P2 { double x, y; };
struct Aff {  // output point -> input point
  double a, b, c, d, e, f;
  P2 operator()(P2 p) const { return {a * p.x + b * p.y + c, d * p.x + e * p.y + f}; }
};
static Img shrink(const Img& s, int k) {
  Img o{s.w / k, s.h / k, {}}; o.px.resize(size_t(o.w) * o.h * 4);
  for (int y = 0; y < o.h; y++) for (int x = 0; x < o.w; x++) for (int c = 0; c < 3; c++) {
    unsigned t = 0;
    for (int j = 0; j < k; j++) for (int i = 0; i < k; i++) t += s.px[(size_t(y * k + j) * s.w + x * k + i) * 4 + c];
    o.px[(size_t(y) * o.w + x) * 4 + c] = (t + k * k / 2) / (k * k);
  }
  return o;
}
// Writes w x h samples of the picture into a W-wide planar float buffer.
static void sample(const Img& s, const Aff& A, int w, int h, int W, int H, bool bgr, vector<float>& out) {
  out.assign(size_t(W) * H * 3, 0.f);
  for (int v = 0; v < h; v++) for (int u = 0; u < w; u++) {
    P2 p = A({double(u), double(v)});
    double x = clamp(p.x, 0., s.w - 1.001), y = clamp(p.y, 0., s.h - 1.001);
    int i = int(x), j = int(y); float f = x - i, g = y - j;
    const uint8_t* q = &s.px[(size_t(j) * s.w + i) * 4]; const uint8_t* r = q + size_t(s.w) * 4;
    for (int c = 0; c < 3; c++)
      out[size_t(bgr ? 2 - c : c) * W * H + size_t(v) * W + u] =
          (q[c] * (1 - f) + q[c + 4] * f) * (1 - g) + (r[c] * (1 - f) + r[c + 4] * f) * g;
  }
}

// ---- models ----
struct Face { float score = 0; P2 c{}; double size = 0; P2 k[5]{}; };
class Net {
 public:
  Net(Ort::Env& env, const string& path, int threads) : s_(nullptr) {
    Ort::SessionOptions o; o.SetIntraOpNumThreads(threads); o.SetInterOpNumThreads(1); o.SetLogSeverityLevel(3);
    o.AddConfigEntry("session.intra_op.allow_spinning", "0");
    s_ = Ort::Session(env, path.c_str(), o);
    Ort::AllocatorWithDefaultOptions a;
    in_ = s_.GetInputNameAllocated(0, a).get();
    for (size_t i = 0; i < s_.GetOutputCount(); i++) out_.push_back(s_.GetOutputNameAllocated(i, a).get());
  }
  vector<Ort::Value> run(vector<float>& x, int W, int H) {
    int64_t d[4] = {1, 3, H, W};
    auto m = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    auto t = Ort::Value::CreateTensor<float>(m, x.data(), x.size(), d, 4);
    const char* i = in_.c_str(); vector<const char*> o; for (auto& n : out_) o.push_back(n.c_str());
    return s_.Run(Ort::RunOptions{nullptr}, &i, &t, 1, o.data(), o.size());
  }
  const vector<string>& outs() const { return out_; }
 private:
  Ort::Session s_; string in_; vector<string> out_;
};
struct Brain {
  Ort::Env env{ORT_LOGGING_LEVEL_ERROR, "pad-face"};
  Net yunet, sface;
  vector<float> buf;
  struct { float score = 0; int turn = 0; double x = 0, y = 0, size = 0; } rough;  // best hint so far, for the log
  Brain() : yunet(env, conf["models"] + "/yunet-dynamic.onnx", int(num("threads"))),
            sface(env, conf["models"] + "/sface.onnx", int(num("threads"))) {
    // The first run of a model is slow. Do it now, while the camera is still starting.
    Img z{160, 120, vector<uint8_t>(160 * 120 * 4)}; Aff I{1, 0, 0, 0, 1, 0};
    detect(z, I, 160, 120); detect(z, I, 120, 160); detect(z, I, 128, 128); sample(z, I, 112, 112, 112, 112, false, buf); sface.run(buf, 112, 112);
  }

  Face detect(const Img& s, const Aff& A, int w, int h) {
    int W = (w + 31) / 32 * 32, H = (h + 31) / 32 * 32;
    sample(s, A, w, h, W, H, true, buf);
    auto r = yunet.run(buf, W, H); map<string, const float*> o;
    for (size_t i = 0; i < r.size(); i++) o[yunet.outs()[i]] = r[i].GetTensorData<float>();
    Face best;
    for (int st : {8, 16, 32}) {
      string q = "_" + to_string(st); int cols = W / st, n = cols * (H / st);
      const float *cl = o.at("cls" + q), *ob = o.at("obj" + q), *bb = o.at("bbox" + q), *kp = o.at("kps" + q);
      for (int i = 0; i < n; i++) {
        float sc = sqrt(clamp(cl[i], 0.f, 1.f) * clamp(ob[i], 0.f, 1.f));
        if (sc <= best.score) continue;
        int c = i % cols, y = i / cols;
        best.score = sc; best.c = {(c + bb[i * 4]) * st, (y + bb[i * 4 + 1]) * st};
        best.size = max(exp(bb[i * 4 + 2]), exp(bb[i * 4 + 3])) * st;
        for (int k = 0; k < 5; k++) best.k[k] = {(kp[i * 10 + k * 2] + c) * st, (kp[i * 10 + k * 2 + 1] + y) * st};
      }
    }
    return best;
  }
  // Rough search on the small picture turned by r quarter turns, then exact points from the full one.
  Face find(const Img& small, const Img& full, int r) {
    double w = small.w - 1, h = small.h - 1, k = double(full.w) / small.w;
    static const int L[4][4] = {{1, 0, 0, 1}, {0, 1, -1, 0}, {-1, 0, 0, -1}, {0, -1, 1, 0}};
    const int* l = L[r];
    Aff A{double(l[0]), double(l[1]), r == 2 || r == 3 ? w : 0, double(l[2]), double(l[3]), r == 1 || r == 2 ? h : 0};
    Face f = detect(small, A, r % 2 ? small.h : small.w, r % 2 ? small.w : small.h);
    P2 c = A(f.c); if (f.score > rough.score) rough = {f.score, r, c.x / small.w, c.y / small.h, f.size / small.w};
    if (f.score < 0.35) { f.score = 0; return f; }  // the closer look below decides
    c = {(c.x + .5) * k - .5, (c.y + .5) * k - .5};
    double z = f.size * k * 1.6 / 128;
    Aff B{l[0] * z, l[1] * z, c.x - (l[0] + l[1]) * z * 64, l[2] * z, l[3] * z, c.y - (l[2] + l[3]) * z * 64};
    Face g = detect(full, B, 128, 128);
    for (auto& p : g.k) p = B(p);
    g.c = B(g.c); g.size *= z;
    return g;
  }
  vector<float> embed(const Img& s, const Face& f) {
    static const P2 T[5] = {{38.2946, 51.6963}, {73.5318, 51.5014}, {56.0252, 71.7366}, {41.5493, 92.3655}, {70.7299, 92.2041}};
    P2 mt{}, mk{}; for (int i = 0; i < 5; i++) { mt.x += T[i].x / 5; mt.y += T[i].y / 5; mk.x += f.k[i].x / 5; mk.y += f.k[i].y / 5; }
    double re = 0, im = 0, n = 0;
    for (int i = 0; i < 5; i++) {
      double a = T[i].x - mt.x, b = T[i].y - mt.y, c = f.k[i].x - mk.x, d = f.k[i].y - mk.y;
      re += a * c + b * d; im += a * d - b * c; n += a * a + b * b;
    }
    re /= n; im /= n;
    Aff A{re, -im, mk.x - re * mt.x + im * mt.y, im, re, mk.y - im * mt.x - re * mt.y};
    sample(s, A, 112, 112, 112, 112, false, buf);
    auto r = sface.run(buf, 112, 112); const float* p = r[0].GetTensorData<float>();
    vector<float> e(p, p + 128); double q = 0; for (float x : e) q += x * x;
    for (float& x : e) x /= sqrt(q);
    return e;
  }
};

// ---- enrolled faces ----
using Vecs = vector<vector<float>>;
static string storePath(uid_t u) { return conf["store"] + "/" + to_string(u) + ".faces"; }
static Vecs loadFaces(const string& p, bool own) {
  Vecs v; FILE* f = fopen(p.c_str(), "rb"); if (!f) return v;
  struct stat s; fstat(fileno(f), &s);
  if (own && (s.st_uid || (s.st_mode & 077))) die("%s must belong to root and be private", p.c_str());
  for (vector<float> e(128); fread(e.data(), 4, 128, f) == 128;) v.push_back(e);
  fclose(f); return v;
}
static void saveFaces(const string& p, const Vecs& v) {
  mkdir(conf["store"].c_str(), 0700); umask(077);
  string t = p + ".new"; FILE* f = fopen(t.c_str(), "wb"); if (!f) die("cannot write %s", t.c_str());
  bool ok = true; for (auto& e : v) ok &= fwrite(e.data(), 4, 128, f) == 128;
  ok &= !fflush(f) && !fsync(fileno(f)); fclose(f);
  if (!ok || rename(t.c_str(), p.c_str())) die("cannot save %s", p.c_str());
}
static float like(const Vecs& v, const vector<float>& e) {
  float m = -1; for (auto& o : v) { float s = 0; for (int i = 0; i < 128; i++) s += o[i] * e[i]; m = max(m, s); } return m;
}

// ---- camera ----
static bool toImg(GstSample* s, Img& o, GstClockTime& ts) {
  int w = 0, h = 0; auto* st = gst_caps_get_structure(gst_sample_get_caps(s), 0);
  gst_structure_get_int(st, "width", &w); gst_structure_get_int(st, "height", &h);
  GstBuffer* b = gst_sample_get_buffer(s); GstMapInfo m;
  bool ok = gst_buffer_map(b, &m, GST_MAP_READ);
  if (ok) {
    size_t row = m.size / h; ok = row >= size_t(w) * 4;
    if (ok) { o.w = w; o.h = h; o.px.resize(size_t(w) * h * 4); for (int y = 0; y < h; y++) memcpy(&o.px[size_t(y) * w * 4], m.data + y * row, size_t(w) * 4); }
    gst_buffer_unmap(b, &m);
  }
  ts = GST_BUFFER_PTS(b); gst_sample_unref(s); return ok;
}
static const char* SHADER =
    "#version 100\nprecision highp float; varying vec2 v_texcoord; uniform sampler2D tex;\n"
    "void main(){ vec2 p=vec2(1.0/640.0,1.0/480.0);\n"
    " gl_FragColor=0.25*(texture2D(tex,v_texcoord+p*vec2(-1.0,-1.0))+texture2D(tex,v_texcoord+p*vec2(1.0,-1.0))"
    "+texture2D(tex,v_texcoord+p*vec2(-1.0,1.0))+texture2D(tex,v_texcoord+p*vec2(1.0,1.0))); }";
class Camera {
 public:
  Camera() {
    gpu_ = conf["scale"] == "gpu";
    string cam = conf["camera"].empty() ? "" : " camera-name=\"" + conf["camera"] + "\"";
    string d = "libcamerasrc" + cam + " ! video/x-raw,format=RGBx,width=640,height=480 ! ";
    const string sink = "max-buffers=4 drop=true sync=false";
    if (gpu_) d += "tee name=t t. ! queue max-size-buffers=4 leaky=downstream ! appsink name=big " + sink +
        " t. ! queue max-size-buffers=1 leaky=downstream ! glupload ! glcolorconvert ! video/x-raw(memory:GLMemory),format=RGBA"
        " ! glshader name=s ! video/x-raw(memory:GLMemory),format=RGBA,width=160,height=120 ! gldownload"
        " ! video/x-raw,format=RGBA ! appsink name=small max-buffers=1 drop=true sync=false";
    else d += "appsink name=big max-buffers=1 drop=true sync=false";
    GError* e = nullptr; pipe_ = gst_parse_launch(d.c_str(), &e);
    if (!pipe_ || e) die("camera pipeline: %s", e ? e->message : "?");
    big_ = GST_APP_SINK(gst_bin_get_by_name(GST_BIN(pipe_), "big"));
    if (gpu_) {
      small_ = GST_APP_SINK(gst_bin_get_by_name(GST_BIN(pipe_), "small"));
      GstElement* s = gst_bin_get_by_name(GST_BIN(pipe_), "s"); g_object_set(s, "fragment", SHADER, nullptr); gst_object_unref(s);
    }
    gst_element_set_state(pipe_, GST_STATE_PLAYING);
  }
  // The newest frame. The same moment is in both pictures.
  void next(Img& small, Img& full) {
    for (;;) {
      GstClockTime a = 0, b = 0;
      if (!gpu_) { pull(big_, full, b); if (skip_ > 0) { skip_--; continue; } small = shrink(full, 4); return; }
      pull(small_, small, a);
      do pull(big_, full, b); while (b < a);
      if (skip_ > 0) { skip_--; continue; }  // the first pictures are white
      if (a == b) return;
    }
  }
 private:
  void pull(GstAppSink* k, Img& i, GstClockTime& t) {
    GstSample* s = gst_app_sink_try_pull_sample(k, 4 * GST_SECOND);
    if (!s) {
      GstMessage* m = gst_bus_pop_filtered(gst_element_get_bus(pipe_), GST_MESSAGE_ERROR); GError* e = nullptr;
      if (m) gst_message_parse_error(m, &e, nullptr);
      die("no picture from the camera: %s", e ? e->message : "timeout");
    }
    if (!toImg(s, i, t)) die("unexpected picture format");
  }
  GstElement* pipe_; GstAppSink *big_, *small_ = nullptr; bool gpu_; int skip_ = 2;
};
static Img readPicture(const string& p) {
  GError* e = nullptr;
  GstElement* g = gst_parse_launch("filesrc name=f ! decodebin ! videoconvert ! video/x-raw,format=RGBx ! appsink name=a sync=false", &e);
  if (!g || e) die("picture reader: %s", e ? e->message : "?");
  GstElement* f = gst_bin_get_by_name(GST_BIN(g), "f"); g_object_set(f, "location", p.c_str(), nullptr);
  gst_element_set_state(g, GST_STATE_PLAYING);
  GstSample* s = gst_app_sink_try_pull_sample(GST_APP_SINK(gst_bin_get_by_name(GST_BIN(g), "a")), 5 * GST_SECOND);
  Img i; GstClockTime t; if (!s || !toImg(s, i, t)) die("cannot read %s", p.c_str());
  gst_element_set_state(g, GST_STATE_NULL); int k = max(1, int(lround(i.w / 640.)));
  return k > 1 ? shrink(i, k) : i;
}
struct Finder {
  // The tablet may be held in any direction, and YuNet also reports a face for one that is upside down, with wrong
  // points. So look at all four turns: the best score wins, or, with enrolled faces, the turn that looks most like them.
  Brain& b; int r = 0;
  struct Hit { Face f; vector<float> e; float like = -1; };
  Hit operator()(const Img& s, const Img& full, const Vecs* me, float enough) {
    Hit h; int t0 = r;
    for (int i = 0; i < 4; i++) {
      int t = (t0 + i) % 4; Face x = b.find(s, full, t);
      if (x.score < 0.6) { if (h.e.empty() && x.score > h.f.score) h.f = x; continue; }
      if (!me && x.score <= h.f.score) continue;
      auto e = b.embed(full, x); float l = me ? like(*me, e) : -1;
      if (h.e.empty() || (me ? l > h.like : x.score > h.f.score)) { h = {x, e, l}; r = t; }
      if (me && l >= enough) break;
    }
    return h;
  }
};

int main(int argc, char** argv) {
  string cmd = argc > 1 ? argv[1] : "";
  openlog("pad-face", LOG_PID, LOG_AUTH); readConf();
  setenv("LIBCAMERA_LOG_LEVELS", "*:ERROR", 0);
  setenv("GST_GL_PLATFORM", "egl", 1); setenv("GST_GL_API", "gles2", 1); setenv("GST_GL_WINDOW", "surfaceless", 1);
  if (!geteuid()) { mkdir("/var/cache/pad-face", 0700); setenv("GST_REGISTRY", "/var/cache/pad-face/gst.bin", 1); }
  const char* user = getenv("PAM_USER"); passwd* pw = user ? getpwnam(user) : getpwuid(getenv("SUDO_UID") ? atoi(getenv("SUDO_UID")) : getuid());
  if (!pw) die("unknown user");
  string path = storePath(pw->pw_uid);
  try {
    if (cmd == "strangers" && argc > 2) {
      Vecs me = loadFaces(path, true), o = loadFaces(argv[2], false); vector<float> s; for (auto& e : o) s.push_back(like(me, e));
      sort(s.rbegin(), s.rend()); if (s.empty() || me.empty()) die("nothing to compare");
      for (double t : {0.30, 0.34, 0.38, 0.40, 0.42, 0.45, 0.50}) printf("%.2f: %.3f%%\n", t, 100. * count_if(s.begin(), s.end(), [&](float x) { return x >= t; }) / s.size());
      printf("%zu strangers against %zu views, closest %.3f %.3f %.3f\n", s.size(), me.size(), s[0], s[1], s[2]); return 0;
    }
    if (cmd == "verify" && loadFaces(path, true).empty()) return 1;
    if (cmd != "verify" && cmd != "enroll" && cmd != "import" && cmd != "watch" && cmd != "embed" && cmd != "points") die("usage: pad-face verify|enroll|import|watch|embed|strangers");
    auto brain = async(launch::async, [] { return make_unique<Brain>(); });
    gst_init(nullptr, nullptr);
    if (cmd == "import" || cmd == "embed" || cmd == "points") {
      auto b = brain.get(); Vecs v = cmd == "import" ? loadFaces(path, true) : Vecs{}; int added = 0;
      for (int i = 2; i < argc; i++) {
        Img f = readPicture(argv[i]), s = shrink(f, 4); auto hit = Finder{*b}(s, f, nullptr, 0); const Face& x = hit.f;
        if (hit.e.empty()) { fprintf(stderr, "no face (%d of %d)\n", i - 1, argc - 2); continue; }
        auto& e = hit.e;
        if (cmd == "points") { printf("%.1f", x.size); for (auto& p : x.k) printf(" %.2f %.2f", p.x, p.y); puts(""); continue; }
        if (cmd == "embed") { for (float q : e) printf("%.5f ", q); puts(""); continue; }
        printf("%d: size %.0f, closest so far %.3f\n", i - 1, x.size, like(v, e)); v.push_back(e); added++;
      }
      if (added) saveFaces(path, v);
      if (cmd == "import") printf("%zu views enrolled (+%d)\n", v.size(), added);
      return 0;
    }
    Vecs me = loadFaces(path, !geteuid()); Camera cam; auto b = brain.get(); double ready = now();
    Finder find{*b}; Img s, f; int frames = 0, faces = 0, close = 0; float top = -1;
    double limit = cmd == "watch" && argc > 2 ? atof(argv[2]) : cmd == "enroll" ? 25 : num("timeout");
    size_t want = cmd == "enroll" && argc > 2 ? atoi(argv[2]) : 12, had = me.size(); double lastAdd = 0;
    while (now() < ready + limit) {
      cam.next(s, f); double t1 = now(); frames++;
      auto hit = find(s, f, cmd == "enroll" || me.empty() ? nullptr : &me, num("threshold"));
      const Face& x = hit.f; auto& e = hit.e; float sc = hit.like; double t3 = now();
      if (!e.empty()) { faces++; top = max(top, sc); }
      if (cmd == "watch") {
        printf("%.2f frame %d face %.2f size %.0f turn %d score %.3f | %.0f ms\n", t3, frames, x.score, x.size, find.r, sc, (t3 - t1) * 1e3);
        fflush(stdout);
      } else if (cmd == "enroll") {
        if (!e.empty() && x.score >= 0.75 && x.size >= 70 && t3 - lastAdd > 0.4 && like(me, e) < 0.93) {
          me.push_back(e); lastAdd = t3; printf("%zu/%zu\n", me.size() - had, want); fflush(stdout);
          if (me.size() - had >= want) break;
        }
      } else {
        close = sc >= num("threshold2") ? close + 1 : 0;
        if (sc >= num("threshold") || close >= 2) {
          syslog(LOG_INFO, "%s recognised: %.2f s, frame %d, score %.3f, camera and models ready at %.2f s", pw->pw_name, t3, frames, sc, ready);
          _exit(0);  // libcamerasrc can assert while stopping, so leave the camera to the kernel
        }
      }
    }
    if (cmd == "enroll") { if (me.size() > had) saveFaces(path, me); printf("%zu views enrolled (+%zu)\n", me.size(), me.size() - had); fflush(stdout); _exit(me.size() > had ? 0 : 1); }
    if (cmd == "watch") { fflush(stdout); _exit(0); }
    double lum = 0; for (size_t i = 0; i + 3 < s.px.size(); i += 4) lum += s.px[i + 1]; lum /= s.px.size() / 4.;
    syslog(LOG_INFO, "not recognised: %d frames, %d with a face, best score %.3f, ready at %.2f s; best hint %.2f turn %d at %.2f,%.2f size %.2f, brightness %.0f",
           frames, faces, top, ready, b->rough.score, b->rough.turn, b->rough.x, b->rough.y, b->rough.size, lum);
    _exit(1);
  } catch (const exception& e) { die("%s", e.what()); }
}
