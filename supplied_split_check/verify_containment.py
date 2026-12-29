"""Supplied split of the dental OPG dataset: which training files contain a supplied test/validation radiograph, and were its labels copied too?
For every one of the 46 x 558 pairs (plain and mirrored): SIFT matches agreeing with one affine map; for candidates (>=12 matches) the test image is warped onto the training file and correlated inside the matched region.
Reference boxes: a test box counts as present in training when a training box of the same class, mapped back, overlaps it with IoU >= 0.5.
usage: python verify_containment.py <feat46.pkl> <out_dir>"""
import os,sys
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[v]="1"
import pickle,json,numpy as np
from PIL import Image,ImageOps
from joblib import Parallel,delayed
from skimage.measure import ransac; from skimage.transform import AffineTransform
n=lambda p:os.path.basename(p).split('_')[0]
rd=lambda p:np.array([[float(x) for x in l.split()[:5]] for l in open(p.replace('images','labels')[:-4]+'.txt') if l.strip()]).reshape(-1,5)
def match(a,b,ka,kb,r=.8):
    s=a@b.T; t=np.partition(s,-2,axis=1)[:,-2:]; j=s.argmax(1); m=(s.argmax(0)[j]==np.arange(len(a)))&(np.sqrt(np.maximum(0,2-2*t[:,1]))<r*np.sqrt(np.maximum(1e-9,2-2*t[:,0])))&(np.abs(a).sum(1)>0)
    if m.sum()<8: return 0,None,None
    M,q=ransac((ka[m],kb[j[m]]),AffineTransform,min_samples=3,residual_threshold=6,max_trials=300,rng=0); return (0,None,None) if q is None else (int(q.sum()),M,kb[j[m]][q])
def load(p,f=0):
    g=ImageOps.exif_transpose(Image.open(p)).convert('L'); s=640/max(g.size); g=g.resize((round(g.width*s),round(g.height*s)),Image.LANCZOS); return np.asarray(ImageOps.mirror(g) if f else g,float)
def iou(a,b): i=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1])); return i/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-i+1e-9)
def one(i,pkl):
    T,E,ft,fp=pickle.load(open(pkl,'rb')); A=load(E[i]); lt=rd(E[i]); H,W=A.shape; sc=[]; hit=[]; low=[]
    box=[((x-w/2)*W,(y-h/2)*H,(x+w/2)*W,(y+h/2)*H) for _,x,y,w,h in lt]
    for z in range(len(T)):
        r=max((match(fp[i][1],ft[z+f*len(T)][1],fp[i][0],ft[z+f*len(T)][0])+(f,) for f in (0,1)),key=lambda q:q[0]); sc.append(r[0])
        if r[0]<12: continue
        k,M,pt,f=r; B=load(T[z],f); h,w=B.shape; yy,xx=np.mgrid[0:h,0:w]; q=np.round(M.inverse(np.c_[yy.ravel(),xx.ravel()])).astype(int); ok=(q[:,0]>=0)&(q[:,0]<H)&(q[:,1]>=0)&(q[:,1]<W); V=np.full(B.size,np.nan); V[ok]=A[q[ok,0],q[ok,1]]; V=V.reshape(B.shape)
        y0,x0=np.maximum(0,pt.min(0).astype(int)); y1,x1=pt.max(0).astype(int); u,v=V[y0:y1+1,x0:x1+1].ravel(),B[y0:y1+1,x0:x1+1].ravel(); g=~np.isnan(u); c=float(np.corrcoef(u[g],v[g])[0,1]) if g.sum()>50 else 0.
        found=[]
        for cl,x,y,bw,bh in rd(T[z]):
            x=1-x if f else x; P=M.inverse(np.array([[(y+sy*bh/2)*h,(x+sx*bw/2)*w] for sy in(-1,1) for sx in(-1,1)])); b=(P[:,1].min(),P[:,0].min(),P[:,1].max(),P[:,0].max())
            for j,(tb,l) in enumerate(zip(box,lt)):
                if l[0]==cl and iou(b,tb)>=.5: found.append(j)
        hit.append(dict(file=os.path.basename(T[z]),radiograph=n(T[z]),mirrored=bool(f),matches=k,correlation=round(c,3),region_share=round((y1-y0)*(x1-x0)/B.size,3),boxes=sorted(set(found))))
    return dict(radiograph=n(E[i]),set='test' if i<23 else 'valid',classes=[int(l[0]) for l in lt],scores=sc,hits=hit)
if __name__=="__main__":
    pkl,out=sys.argv[1:3]; R=[]
    for r in Parallel(n_jobs=8,return_as='generator')(delayed(one)(i,pkl) for i in range(46)): R.append(r); print(r['set'],r['radiograph'],len(r['hits']),flush=True)
    json.dump(R,open(out+'/containment.json','w'))
