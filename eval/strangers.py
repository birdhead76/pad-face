"""One face vector per LFW person, for 'pad-face strangers'. usage: strangers.py MODELS LFW_DIR FACE_PX NOISE BRIGHT OUT"""
import sys,glob,os,runpy,multiprocessing as mp
import numpy as np
E=runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)),'lfw_eval.py'),run_name='eval')
def init(): E['load']()
def one(p):
    v=E['one'](p)[1]['160avg+refine']; return p,v
if __name__=='__main__':
    F=[sorted(glob.glob(d+'/*.jpg'))[0] for d in sorted(glob.glob(sys.argv[2]+'/lfw/*/'))]
    with mp.Pool(32,init) as pool: R=[v for _,v in pool.imap(one,F,8) if v is not None]
    np.array(R,np.float32).tofile(sys.argv[6]); print(len(R),'of',len(F))
