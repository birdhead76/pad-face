#!/usr/bin/python3 -I
"""시험 창: 얼굴 확인을 눌러 보고 걸린 시간을 본다. 잠금 화면은 건드리지 않는다. test/root-helper.sh가 떠 있어야 한다."""
import threading,time,gi
gi.require_version('Gtk','4.0'); gi.require_version('Adw','1')
from gi.repository import Adw,GLib,Gtk
R='/run/pad-face-test/'
class App(Adw.Application):
    def __init__(self): super().__init__(application_id='local.pad.FaceWindow'); self.n=self.ok=0
    def do_activate(self):
        if self.get_active_window(): return self.get_active_window().present()
        p=Gtk.CssProvider(); p.load_from_string('.res{font-size:22pt;font-weight:bold;}')
        w=Adw.ApplicationWindow(application=self,title='새 얼굴 인식 시험',default_width=640,default_height=520)
        Gtk.StyleContext.add_provider_for_display(w.get_display(),p,700)
        b=Gtk.Box(orientation=1,spacing=18,margin_top=18,margin_bottom=18,margin_start=24,margin_end=24); self.bs=[]
        for t,c,k in (('① 얼굴로 풀기 시험','verify','suggested-action'),('② 지금 얼굴 더 등록하기','enroll','pill')):
            x=Gtk.Button(label=t,height_request=90,css_classes=[k,'title-1']); x.connect('clicked',self.go,c); b.append(x); self.bs.append(x)
        self.res=Gtk.Label(label='카메라를 보고 ①을 누르세요',wrap=True,justify=2,css_classes=['res'],vexpand=True); b.append(self.res)
        t=Adw.ToolbarView(content=b); t.add_top_bar(Adw.HeaderBar()); w.set_content(t); w.present()
    def go(self,_,c):
        for x in self.bs: x.set_sensitive(False)
        self.res.set_label('확인 중…' if c=='verify' else '카메라를 보면서 고개를\n천천히 조금씩 움직여 주세요'); threading.Thread(target=self.work,args=(c,),daemon=True).start()
    def work(self,c):
        try:
            t=time.time()
            with open(R+'cmd','w') as f: f.write(c+'\n')
            with open(R+'out') as f: code,msg=f.read().split(' ',1)
            if c=='verify':
                self.n+=1; self.ok+=code=='0'; m=('✅ 풀렸습니다  %.1f초'%(time.time()-t) if code=='0' else '❌ 못 알아봤습니다')+'\n%d번 중 %d번 성공'%(self.n,self.ok)
            else: m=('✅ 등록했습니다\n' if code=='0' else '❌ 새로 등록할 장면이 없습니다\n')+msg.strip()
        except OSError as e: m='시험 준비가 안 됐습니다: %s'%e
        GLib.idle_add(self.end,m)
    def end(self,m):
        self.res.set_label(m)
        for x in self.bs: x.set_sensitive(True)
App().run([])
