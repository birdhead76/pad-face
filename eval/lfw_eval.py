"""LFW pairs through YuNet + SFace, with the face as large as it is on the tablet camera (640x480 frame).
usage: lfw_eval.py MODELS LFW_DIR FACE_PX NOISE BRIGHT"""
import sys,os,multiprocessing as mp
os.environ['OMP_NUM_THREADS']='1'
import numpy as np, onnx, onnxruntime as ort
from PIL import Image
M,D,FP,NOISE,BR=sys.argv[1],sys.argv[2],float(sys.argv[3]),float(sys.argv[4]),float(sys.argv[5])
T=np.array([[38.2946,51.6963],[73.5318,51.5014],[56.0252,71.7366],[41.5493,92.3655],[70.7299,92.2041]])
def so():
    o=ort.SessionOptions(); o.intra_op_num_threads=1; o.inter_op_num_threads=1; o.log_severity_level=3; return o
def load():
    global Y,S,N
    m=onnx.load(M+'/yunet.onnx')
    for t in list(m.graph.input)+list(m.graph.output):
        for i,d in enumerate(t.type.tensor_type.shape.dim):
            if i>0 and not(t.name=='input' and i==1) : d.dim_param='%s_%d'%(t.name,i)
    del m.graph.value_info[:]
    Y=ort.InferenceSession(m.SerializeToString(),so(),providers=['CPUExecutionProvider']); N=[o.name for o in Y.get_outputs()]
    S=ort.InferenceSession(M+'/sface.onnx',so(),providers=['CPUExecutionProvider'])
def det(a):
    h,w=a.shape[:2]; H,W=-(-h//32)*32,-(-w//32)*32
    x=np.zeros((H,W,3),np.float32); x[:h,:w]=a[:,:,::-1]
    o=dict(zip(N,Y.run(None,{Y.get_inputs()[0].name:x.transpose(2,0,1)[None]}))); best=(0,None,None)
    for s in (8,16,32):
        sc=np.sqrt(np.clip(o['cls_%d'%s],0,1)*np.clip(o['obj_%d'%s],0,1)).reshape(-1); i=int(sc.argmax())
        if sc[i]>best[0]:
            r,c=divmod(i,W//s); b=o['bbox_%d'%s].reshape(-1,4)[i]; k=o['kps_%d'%s].reshape(-1,5,2)[i]
            cx,cy=(c+b[0])*s,(r+b[1])*s; bw,bh=np.exp(b[2:])*s
            best=(float(sc[i]),np.array([cx,cy,bw,bh]),(k+[c,r])*s)
    return best
def warp(a,A,n):  # A maps output -> input, bilinear
    y,x=np.mgrid[0:n,0:n]; q=A@np.stack([x.ravel(),y.ravel(),np.ones(n*n)]); X=np.clip(q[0],0,a.shape[1]-1.001); Yy=np.clip(q[1],0,a.shape[0]-1.001)
    i,j=X.astype(int),Yy.astype(int); f,g=(X-i)[:,None],(Yy-j)[:,None]
    return ((a[j,i]*(1-f)+a[j,i+1]*f)*(1-g)+(a[j+1,i]*(1-f)+a[j+1,i+1]*f)*g).reshape(n,n,3)
def align(a,k):
    z=(k-k.mean(0))@np.array([1,1j]); t=(T-T.mean(0))@np.array([1,1j]); m=(np.conj(t)*z).sum()/(np.abs(t)**2).sum()
    R=np.array([[m.real,-m.imag],[m.imag,m.real]]); return warp(a,np.c_[R,k.mean(0)-R@T.mean(0)],112)
def emb(a,k):
    e=S.run(None,{S.get_inputs()[0].name:align(a,k).transpose(2,0,1)[None].astype(np.float32)})[0][0]; return e/np.linalg.norm(e)
def box(a,f): h,w=a.shape[0]//f*f,a.shape[1]//f*f; return a[:h,:w].reshape(h//f,f,w//f,f,3).mean((1,3))
def one(p):
    im=Image.open(p).convert('RGB'); k=FP/95.; im=im.resize((round(250*k),)*2,Image.BILINEAR); rg=np.random.default_rng(abs(hash(p))%2**32)
    c=np.full((480,640,3),110,np.uint8); w=im.width; x,y=rg.integers(0,max(1,640-w)),rg.integers(0,max(1,480-w)); c[y:y+w,x:x+w]=np.asarray(im)[:480,:640]
    a=np.clip(np.round(c*BR+rg.normal(0,NOISE,c.shape)),0,255).astype(np.float32)
    if os.environ.get('NORM'):  # what pad-face does in the dark: lift the picture before looking for a face
        a=np.clip(a*min(6,max(1,100/a[y:y+w,x:x+w].mean())),0,255)
    out={}
    for n,f,smp in (('160avg',4,0),) if os.environ.get('SHORT') else (('640',1,0),('320avg',2,0),('160avg',4,0),('128avg',5,0),('128pick',5,1)):
        t=a[2::5,2::5] if smp else (a if f==1 else box(a,f)); s,b,k=det(t)
        ok=s>.5
        if ok: C=(b[:2]+.5)*f-.5; ok=(x<=C[0]<=x+w and y<=C[1]<=y+w)
        out[n]=emb(a,(k+.5)*f-.5) if ok else None
        if n!='640' and f>=4:
            r=None
            if ok:
                C=(b[:2]+.5)*f-.5; z=max(b[2:])*f*1.6; A=np.array([[z/128,0,C[0]-z/2],[0,z/128,C[1]-z/2]])
                s2,_,k2=det(warp(a,A,128))
                if s2>.5: r=emb(a,k2*z/128+C-z/2)
            out[n+'+refine']=r
    return p,out
if __name__=='__main__':
    P=[];L=open(D+'/pairs.txt').read().split('\n')[1:]
    g=lambda n,i:'%s/lfw/%s/%s_%04d.jpg'%(D,n,n,int(i))
    for l in L:
        q=l.split('\t')
        if len(q)==3: P.append((g(q[0],q[1]),g(q[0],q[2]),1))
        elif len(q)==4: P.append((g(q[0],q[1]),g(q[2],q[3]),0))
    F=sorted({p for q in P for p in q[:2]})
    with mp.Pool(32,load) as pool: E=dict(pool.imap_unordered(one,F,8))
    print('face %dpx noise %g bright %g, %d photos, %d pairs'%(FP,NOISE,BR,len(F),len(P)))
    for n in E[F[0]]:
        found=sum(E[f][n] is not None for f in F)/len(F)
        sc=np.array([(float(E[a][n]@E[b][n]),y) for a,b,y in P if E[a][n] is not None and E[b][n] is not None]); im=np.sort(sc[sc[:,1]==0,0]); ge=sc[sc[:,1]==1,0]
        t=im[int(len(im)*.999)]; print('%-16s found %.1f%%  acc@.363 %.2f%%  thr@FMR0.1%% %.3f -> owner accepted %.1f%%  max stranger %.3f'%(n,100*found,100*np.mean((sc[:,0]>=.363)==sc[:,1]),t,100*np.mean(ge>=t),im[-1]))
