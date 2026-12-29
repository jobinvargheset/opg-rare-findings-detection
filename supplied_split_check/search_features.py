"""Search the 46 supplied test/validation images among the 558 supplied training images (SIFT + affine RANSAC, plain and mirrored). Control: each original vs its own supplied test/valid copy, and each training file vs another version of the same radiograph."""
import os,sys
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[v]="1"
import glob,json,time,warnings,numpy as np; warnings.filterwarnings("ignore")
from PIL import Image,ImageOps; from joblib import Parallel,delayed
from skimage.feature import SIFT; from skimage.measure import ransac; from skimage.transform import AffineTransform; from skimage.exposure import equalize_adapthist
Nk=500
def feat(p,flip):
    g=ImageOps.exif_transpose(Image.open(p)).convert("L"); s=640/max(g.size); g=g.resize((round(g.width*s),round(g.height*s)),Image.LANCZOS); g=ImageOps.mirror(g) if flip else g; d=SIFT(upsampling=1); k,x=np.zeros((Nk,2)),np.zeros((Nk,128),np.float32)
    try: d.detect_and_extract(equalize_adapthist(np.asarray(g)/255.,clip_limit=.01))
    except RuntimeError: return k,x
    i=np.argsort(-d.sigmas)[:Nk]; q=d.descriptors[i].astype(np.float32); q/=np.linalg.norm(q,axis=1,keepdims=True)+1e-9; k[:len(i)]=d.keypoints[i]; x[:len(i)]=q; return k,x
def pair(a,b,ka,kb,r=.8):
    s=a@b.T; t=np.partition(s,-2,axis=1)[:,-2:]; j=s.argmax(1); m=(s.argmax(0)[j]==np.arange(len(a)))&(np.sqrt(np.maximum(0,2-2*t[:,1]))<r*np.sqrt(np.maximum(1e-9,2-2*t[:,0])))&(np.abs(a).sum(1)>0)
    if m.sum()<8: return 0
    _,q=ransac((ka[m],kb[j[m]]),AffineTransform,min_samples=3,residual_threshold=6,max_trials=300,rng=0); return int(q.sum()) if q is not None else 0
def row(i,E,T,fp,ft,n):
    o=[]
    for z,p in enumerate(T):
        v=max(pair(fp[i][1],ft[z][1],fp[i][0],ft[z][0]),pair(fp[i][1],ft[z+len(T)][1],fp[i][0],ft[z+len(T)][0])); o.append((v,n(p)))
    return sorted(o,reverse=True)[:6]
if __name__=="__main__":
    R,O=sys.argv[1:3]; t0=time.time(); U=glob.glob(R+'/dataset/unpacked/*/Dental OPG (Object Detection)')[0]; n=lambda p:os.path.basename(p).split('_')[0].split('.')[0]
    T=sorted(glob.glob(U+'/Augmented Dataset/train/images/*.jpg')); E=sorted(glob.glob(U+'/Augmented Dataset/test/images/*.jpg'))+sorted(glob.glob(U+'/Augmented Dataset/valid/images/*.jpg'))
    P=Parallel(n_jobs=6); ft=P(delayed(feat)(p,f) for f in(0,1) for p in T); fp=P(delayed(feat)(p,0) for p in E); print('features',round(time.time()-t0),'s',flush=True)
    import pickle; pickle.dump((T,E,ft,fp),open(O+'/feat46.pkl','wb'))
    own=[pair(fp[i][1],b[1],fp[i][0],b[0]) for i,b in enumerate(P(delayed(feat)(U+'/Original Dataset/'+n(p)+'.jpg',0) for p in E))]; print('control: supplied test/valid image vs its original, matches',sorted(own)[:6],'min of 46',flush=True)
    G={}; [G.setdefault(n(p),[]).append(z) for z,p in enumerate(T)]; c=[]
    for k,z in list(G.items())[::4]: a,b=z[0],z[1]; c.append(max(pair(ft[a][1],ft[b][1],ft[a][0],ft[b][0]),pair(ft[a][1],ft[b+len(T)][1],ft[a][0],ft[b+len(T)][0])))
    print('control: two training versions of one radiograph, share >=8:',np.mean(np.array(c)>=8),'of',len(c),sorted(c)[:10],flush=True)
    res={}
    for i,p in enumerate(E): res[n(p)]=row(i,E,T,fp,ft,n); print('test' if i<23 else 'valid',n(p),res[n(p)],round(time.time()-t0),flush=True)
    json.dump(res,open(O+'/sift46.json','w'))
