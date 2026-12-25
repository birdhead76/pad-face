#!/usr/bin/python3
"""1초 영상(.npy)에서 얼굴 점 468개를 따라가며, 움직임만으로 입체가 보이는지 잰다. 숫자만 출력한다.
사용: face3d.py <face_landmarks.onnx> <pad-face 실행 파일 또는 얼굴 5점 "크기 x y ..."> 영상들.npy
모델이 추측한 깊이는 결론에 쓰지 않고, 움직임에서 나온 깊이가 얼굴 모양과 닮았는지 비교할 때만 쓴다."""
import sys,os,struct,subprocess,tempfile,zlib
sys.path[:0]=[os.path.join(os.path.dirname(os.path.abspath(__file__)),'py')]
import numpy as np, onnxruntime as ort
ort.set_default_logger_severity(4)
S=ort.InferenceSession(sys.argv[1],providers=['CPUExecutionProvider']); IN=S.get_inputs()[0].name; OUT=[o.name for o in S.get_outputs()]
def png(p,im):
    H,W,_=im.shape; raw=b''.join(b'\0'+r.tobytes() for r in im); c=lambda t,d: struct.pack('>I',len(d))+t+d+struct.pack('>I',zlib.crc32(t+d))
    open(p,'wb').write(b'\x89PNG\r\n\x1a\n'+c(b'IHDR',struct.pack('>IIBBBBB',W,H,8,2,0,0,0))+c(b'IDAT',zlib.compress(raw,1))+c(b'IEND',b''))
def five(im):
    if not os.path.exists(sys.argv[2]): return np.array(sys.argv[2].split()[1:],float).reshape(5,2)
    with tempfile.TemporaryDirectory(dir='/dev/shm') as t:
        png(t+'/f.png',im); o=subprocess.run([sys.argv[2],'points',t+'/f.png'],capture_output=True,text=True).stdout.split()
    return np.array(o[1:],float).reshape(5,2) if o else None
def mesh(im,c,ax,half):                                  # 얼굴 가운데 c, 오른쪽 방향 ax(단위 벡터), 반쪽 크기 half
    q=(np.arange(256)+.5)/128-1; u,v=np.meshgrid(q,q); ay=np.array([-ax[1],ax[0]])
    x=(c[0]+(u*ax[0]+v*ay[0])*half).clip(0,im.shape[1]-1.01); y=(c[1]+(u*ax[1]+v*ay[1])*half).clip(0,im.shape[0]-1.01)
    i,j=x.astype(int),y.astype(int); a,b=(x-i)[...,None],(y-j)[...,None]
    z=(im[j,i]*(1-a)*(1-b)+im[j,i+1]*a*(1-b)+im[j+1,i]*(1-a)*b+im[j+1,i+1]*a*b)/255
    r=S.run(None,{IN:z[None].astype(np.float32)}); k=max(r,key=lambda t:t.size).reshape(478,3)[:468]
    w=k/128; w[:,:2]-=1; return c+(w[:,:1]*ax+w[:,1:2]*ay)*half, w[:,2]*half
def homog(a,b):                                          # a를 b로 옮기는 평면 변환
    for A in [np.zeros((2*len(a),8))]:
        x,y=a.T; o,z=np.ones(len(a)),np.zeros(len(a)); A[0::2]=np.stack([x,y,o,z,z,z,-x*b[:,0],-y*b[:,0]],1); A[1::2]=np.stack([z,z,z,x,y,o,-x*b[:,1],-y*b[:,1]],1)
        h=np.append(np.linalg.lstsq(A,b.ravel(),rcond=None)[0],1).reshape(3,3)
    p=np.c_[a,np.ones(len(a))]@h.T; return p[:,:2]/p[:,2:]
def measure(path):
    a=np.load(path).astype(np.float32); P=None
    for k in (len(a)//2,0,-1):
        P=five(a[k].astype(np.uint8))
        if P is not None: break
    if P is None: return print('  no face')
    c=P.mean(0); ax=P[1]-P[0]; ax=ax/np.linalg.norm(ax); half=np.linalg.norm(P[1]-P[0])*2.0
    if np.cross(np.append(ax,0),np.append(P[3]-P[0],0))[2]<0: ax=-ax
    X=[];Z=[]
    order=list(range(k%len(a),len(a)))+list(range(k%len(a)-1,-1,-1)); got={}
    for f in order:
        if f==k%len(a)-1: c,half=c0,h0
        for _ in range(2 if f==order[0] else 1):
            p,z=mesh(a[f],c,ax,half); lo,hi=p.min(0),p.max(0); c,half=(lo+hi)/2,(hi-lo).max()*.75
        if f==order[0]: c0,h0=c,half
        got[f]=(p,z)
    X=np.array([got[f][0] for f in range(len(a))]); Z=np.array([got[f][1] for f in range(len(a))]).mean(0)
    eye=np.linalg.norm(X[:,33]-X[:,263],axis=1).mean(); m=X.mean(0); N=len(m)
    B=np.c_[np.ones(N),(m-m.mean(0))/eye]; flat=lambda v: v-B@np.linalg.lstsq(B,v,rcond=None)[0]
    d=flat(Z/eye); R=np.array([flat((X[t]-m)/eye) for t in range(len(X))])      # 평면 움직임을 뺀 나머지
    M=R.transpose(0,2,1).reshape(-1,N); u,s,vt=np.linalg.svd(M,full_matrices=False); cor=lambda x,y: np.corrcoef(x,y)[0,1]
    hr=np.array([homog(m,x)-x for x in X]); rest=(hr**2).sum(2).mean()**.5/eye*100
    par=M@d/(d@d); share=((par[:,None]*d)**2).sum()/(M**2).sum()
    jit=np.diff(M.reshape(len(X),2,N),axis=0).std()/2**.5*100
    mv=(X.mean(1)-X.mean((0,1))); print('  outer eyes %.0f px, whole face moved %.2f px, beyond flat %.2f%%, frame jitter %.2f%%'%(eye,mv.std(0).max(),rest,jit))
    print('  shape from motion looks like a face: %.2f | motion explained by depth %.0f%% | depth motion size %.2f%% | strongest pattern %.0f%%'%(abs(cor(vt[0],d)),100*share,100*(par.reshape(-1,2).std(0).max()*d.std()),100*s[0]**2/(s**2).sum()))
for p in sys.argv[3:]: print(p.split('/')[-1]); measure(p)
