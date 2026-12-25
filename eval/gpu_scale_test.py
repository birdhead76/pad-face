"""On the tablet: camera 640x480 -> 160x120 average on the GPU inside GStreamer, checked against a CPU average."""
import os,sys,time
sys.path.insert(0,'/data/work/face-test/ort')
os.environ.setdefault('GST_GL_PLATFORM','egl'); os.environ.setdefault('GST_GL_API','gles2')
import numpy as np, gi
gi.require_version('Gst','1.0'); from gi.repository import Gst
Gst.init(None); mode=sys.argv[1]
SH='''#version 100
precision highp float; varying vec2 v_texcoord; uniform sampler2D tex;
void main(){ vec2 p=vec2(1.0/640.0,1.0/480.0); vec4 s=vec4(0.0);
 s+=texture2D(tex,v_texcoord+p*vec2(-1.0,-1.0)); s+=texture2D(tex,v_texcoord+p*vec2(1.0,-1.0));
 s+=texture2D(tex,v_texcoord+p*vec2(-1.0,1.0)); s+=texture2D(tex,v_texcoord+p*vec2(1.0,1.0)); gl_FragColor=s*0.25; }'''
src='libcamerasrc camera-name="/base/soc@0/cci@ac50000/i2c-bus@0/camera@20" ! video/x-raw,format=RGBx,width=640,height=480 ! tee name=t t. ! queue max-size-buffers=2 leaky=downstream ! appsink name=big max-buffers=2 drop=true sync=false t. ! queue max-size-buffers=2 leaky=downstream ! '
tail=' ! appsink name=small max-buffers=2 drop=true sync=false'
gpu='glupload ! glcolorconvert ! video/x-raw(memory:GLMemory),format=RGBA ! glshader name=s ! video/x-raw(memory:GLMemory),format=RGBA,width=160,height=120 ! gldownload ! video/x-raw,format=RGBA'
t0=time.time(); p=Gst.parse_launch(src+(gpu if mode=='gpu' else 'identity')+tail)
if mode=='gpu': p.get_by_name('s').set_property('fragment',SH)
small,big=p.get_by_name('small'),p.get_by_name('big'); p.set_state(Gst.State.PLAYING)
def arr(s):
    b=s.get_buffer(); st=s.get_caps().get_structure(0); w,h=st.get_value('width'),st.get_value('height'); ok,m=b.map(Gst.MapFlags.READ); a=np.frombuffer(m.data,np.uint8)[:w*h*4].reshape(h,w,4)[:,:,:3].copy(); b.unmap(m); return a,b.pts
B={};d=[];lat=[];n=0;c0=None
while n<60:
    s=small.emit('try-pull-sample',6*Gst.SECOND)
    if not s: m=p.get_bus().pop_filtered(Gst.MessageType.ERROR); print(mode,'FAILED',m.parse_error() if m else 'timeout'); break
    a,ts=arr(s); now=p.get_clock().get_time()-p.get_base_time()
    if n==0: print(mode,'first %.2fs'%(time.time()-t0),a.shape)
    if n==10: c0=(time.time(),time.process_time())
    if n>=10: lat.append((now-ts)/1e6)
    g=big.emit('try-pull-sample',Gst.SECOND)
    if g: f,ts2=arr(g); B[ts2]=f
    if mode=='gpu' and ts in B and n>5: d.append(np.abs(a.astype(float)-B[ts].reshape(120,4,160,4,3).mean((1,3))).mean())
    if mode!='gpu' and n>5: x=time.perf_counter(); a.reshape(120,4,160,4,3).mean((1,3)); d.append((time.perf_counter()-x)*1e3)
    n+=1
if n==60:
    w=time.time()-c0[0]; print(mode,'fps %.1f process cpu %.0f%% latency median %.1f ms'%(49/w,100*(time.process_time()-c0[1])/w,np.median(lat)),('diff vs cpu average %.2f/255 (%d frames)'if mode=='gpu' else 'numpy average %.1f ms (%d)')%(np.median(d),len(d)))
sys.stdout.flush(); os._exit(0)
