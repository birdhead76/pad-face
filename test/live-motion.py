#!/usr/bin/python3
"""1초 영상(.npy, 장면x480x640x3)에서 얼굴 부위별 움직임을 잰다. 숫자만 출력한다.
칸마다 픽셀을 서로 다른 두 묶음으로 나눠 따로 잰다. 두 묶음이 같이 움직인 만큼만 진짜 움직임이고 나머지는 잡음이다."""
import sys,subprocess,struct,zlib,numpy as np
pf=sys.argv[2] if len(sys.argv)>2 else 'pad-face'
a=np.load(sys.argv[1]); n,H,W,_=a.shape; g=a.astype(np.float32).mean(3); ref=g.mean(0)
def png(p,im):
    raw=b''.join(b'\0'+r.tobytes() for r in im); c=lambda t,d: struct.pack('>I',len(d))+t+d+struct.pack('>I',zlib.crc32(t+d))
    open(p,'wb').write(b'\x89PNG\r\n\x1a\n'+c(b'IHDR',struct.pack('>IIBBBBB',W,H,8,2,0,0,0))+c(b'IDAT',zlib.compress(raw,1))+c(b'IEND',b''))
import tempfile,os
with tempfile.TemporaryDirectory(dir='/dev/shm') as t:
    png(t+'/f.png',a.mean(0).round().astype(np.uint8)); o=subprocess.run([pf,'points',t+'/f.png'],capture_output=True,text=True).stdout.split()
if not o: sys.exit('no face')
size=float(o[0]); P=np.array(o[1:],float).reshape(5,2); eye=np.linalg.norm(P[0]-P[1]); print('face width %.0f px, between eyes %.0f px'%(size,eye))
print('noise per pixel %.2f (of 255)'%(np.diff(g,axis=0).std()/2**.5))
c=P.mean(0); half_w=1.25*eye
x0,x1=int(max(2,c[0]-half_w)),int(min(W-3,c[0]+half_w)); y0,y1=int(max(2,c[1]-half_w*1.1)),int(min(H-3,c[1]+half_w*1.1))
Y,X=np.mgrid[y0:y1,x0:x1].astype(np.float64); u,v=(X-c[0])/eye,(Y-c[1])/eye
def blur(z):
    for ax in (0,1): z=(np.roll(z,1,ax)+2*z+np.roll(z,-1,ax))/4
    return z
f=np.array([blur(blur(z)) for z in g])
def warp(z,p):                                        # 평평한 면의 움직임(8개 값)대로 옮긴 그림
    d=1+p[6]*u+p[7]*v; x=((u+p[0]+p[1]*u+p[2]*v)/d*eye+c[0]).clip(0,W-2); y=((v+p[3]+p[4]*u+p[5]*v)/d*eye+c[1]).clip(0,H-2)
    i,j=x.astype(int),y.astype(int); a,b=x-i,y-j
    return z[j,i]*(1-a)*(1-b)+z[j,i+1]*a*(1-b)+z[j+1,i]*(1-a)*b+z[j+1,i+1]*a*b
par=np.zeros((n,8)); ref=f[n//2][y0:y1,x0:x1]
for turn in range(3):
    gy,gx=np.gradient(ref); gx,gy=gx*eye,gy*eye; gu=gx*u+gy*v
    J=np.stack([gx,gx*u,gx*v,gy,gy*u,gy*v,-gu*u,-gu*v,ref,np.ones_like(ref)],-1).reshape(-1,10); G=J.T@J+np.eye(10)*1e-3
    for k in range(n):
        for _ in range(8):
            e=(warp(f[k],par[k])-ref).ravel(); w=1/(1+(e/12)**2); s=np.linalg.solve((J*w[:,None]).T@J+np.eye(10)*1e-3,(J*w[:,None]).T@e); par[k]-=s[:8]
            if np.abs(s[:8]).max()<1e-5: break
    al=np.array([warp(f[k],par[k]) for k in range(n)]); ref=al.mean(0)
move=par[:,[0,3]]*eye; print('whole face moved: %.2f px (largest step %.2f)'%(move.std(0).max(),np.abs(np.diff(move,axis=0)).max()), '| turning/tilt %.4f'%par[:,[1,2,4,5,6,7]].std(0).max(), '| leftover change %.2f'%(al-ref).std())
gy,gx=np.gradient(ref); part=((Y//6+X//6)%2).astype(bool)
r=eye*.2; T=[];Q=[]
for j in np.arange(-1.1,1.11,.3):
    for i in np.arange(-.9,.91,.3):
        s=(abs(u-i)<.2)&(abs(v-j)<.2); m=[]
        for h in (part&s,~part&s):
            A=np.stack([gx[h],gy[h],ref[h],np.ones(h.sum())],1); GG=A.T@A
            if h.sum()<60 or np.linalg.eigvalsh(GG[:2,:2])[0]<h.sum()*.5: m=None; break
            m.append(-np.linalg.solve(GG+np.eye(4)*1e-6,A.T@(al[:,h]-ref[h]).T)[:2].T)
        if m is not None: T.append(m); Q.append((i,j))
T=np.array(T); T-=T.mean(2,keepdims=True); q=(T[:,0]*T[:,1]).mean((1,2)); rt=lambda z: np.sign(z)*abs(z)**.5
print('patches %d, movement beyond a flat picture: median %.3f px, mean %.3f px'%(len(T),rt(np.median(q)),rt(q.mean())))
M=T.mean(1).reshape(len(T),-1); s=np.linalg.svd(M,compute_uv=False)**2; print('share of the strongest pattern %.0f%%'%(100*s[0]/s.sum()))
for j in sorted({b for _,b in Q}): print('  '+' '.join('%6.3f'%rt(q[Q.index((i,j))]) if (i,j) in Q else '   .  ' for i in np.arange(-.9,.91,.3)))
