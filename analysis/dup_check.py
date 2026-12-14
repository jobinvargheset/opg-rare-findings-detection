"""Post hoc checks on the original images: run inputs, class names, duplicate radiographs. Run with Anaconda Python."""
import os,glob,json,hashlib,collections,re,warnings,numpy as np,pandas as pd; warnings.filterwarnings("ignore")
from PIL import Image,ImageOps
from skimage.feature import SIFT; from skimage.measure import ransac; from skimage.transform import AffineTransform; from skimage.exposure import equalize_adapthist
from joblib import Parallel,delayed
H=os.path.dirname(os.path.abspath(__file__)); R=os.path.join(H,"..","dataset","unpacked","Dental OPG XRAY Dataset"); D=os.path.join(R,"Dental OPG (Object Detection)")
O=os.path.join(D,"Original Dataset"); K=os.path.join(R,"Dental OPG (Classification)")
NM={0:"Caries",1:"Infection",2:"Impacted teeth",3:"Fractured Teeth",4:"BDC-BDR",5:"Healthy Teeth"}
def feat(p,flip=False,long=640):
    g=ImageOps.exif_transpose(Image.open(p)).convert("L"); s=long/max(g.size); g=g.resize((round(g.width*s),round(g.height*s)),Image.LANCZOS)
    if flip: g=ImageOps.mirror(g)
    d=SIFT(upsampling=1); 
    try: d.detect_and_extract(equalize_adapthist(np.asarray(g)/255.,clip_limit=.01))
    except RuntimeError: return np.zeros((0,2)),np.zeros((0,128),np.float32)
    k,x=d.keypoints,d.descriptors.astype(np.float32); i=np.argsort(-d.sigmas)[:900]; x=x[i]; x/=np.linalg.norm(x,axis=1,keepdims=True)+1e-9
    return k[i].astype(float),x
N=500   # strongest keypoints per image
def counts(a,B,r=.8):
    """Mutual ratio-test matches between descriptors a (n,128) and a stack B (m,N,128)."""
    w=len(a); s=(a@B.reshape(-1,128).T).reshape(w,len(B),-1).transpose(1,0,2)   # (m,n,N)
    t=np.partition(s,-2,axis=2)[:,:,-2:]; m2,m1=t[...,0],t[...,1]; n=s.argmax(2); back=s.argmax(1); mut=np.take_along_axis(back,n,1)==np.arange(w)
    return ((np.sqrt(np.maximum(0,2-2*m1))<r*np.sqrt(np.maximum(1e-9,2-2*m2)))&mut&(np.abs(a).sum(1)>0)),n
def inl(ka,kb,ok,n):
    if ok.sum()<6: return 0
    _,q=ransac((ka[ok],kb[n[ok]]),AffineTransform,min_samples=3,residual_threshold=6,max_trials=300,rng=0); return int(q.sum()) if q is not None else 0
def pad(f): k,x=f; z=np.zeros((N,128),np.float32); z[:len(x[:N])]=x[:N]; kk=np.zeros((N,2)); kk[:len(k[:N])]=k[:N]; return kk,z
if __name__=="__main__":
    F={os.path.splitext(os.path.basename(p))[0]:p for p in sorted(glob.glob(os.path.join(O,"*.jpg")))}
    rd=lambda p:np.array([[float(v) for v in l.split()[:5]] for l in open(p) if l.strip()] if os.path.exists(p) else []).reshape(-1,5)
    lab={u:rd(p[:-4]+".txt") for u,p in F.items()}; fo=json.load(open(os.path.join(H,"..","results","results","folds.json")))
    ids=set(sum((fo["0"]["0"][s] for s in("train","val","test")),[])); print("images",len(F),"| same ids as run:",ids==set(F))
    print("boxes",sum(map(len,lab.values())),dict(sorted(collections.Counter(int(c) for l in lab.values() for c in l[:,0]).items())))
    md=lambda p:hashlib.md5(open(p,"rb").read()).hexdigest(); h=collections.defaultdict(list); [h[md(p)].append(u) for u,p in F.items()]
    print("byte-identical groups:",[v for v in h.values() if len(v)>1]); dif=0
    for i,n in NM.items():
        fn={os.path.splitext(os.path.basename(p))[0]:p for p in glob.glob(os.path.join(K,n,"*.jpg"))}; L={u for u in F if i in lab[u][:,0]}
        same=sum(1 for u,p in fn.items() if u in F and md(p)==md(F[u])); print(f"{n:16s} folder {len(fn):3d} | labelled id{i} {len(L):3d} | in both {len(L&set(fn)):3d} | same bytes as original {same} | folder only {sorted(set(fn)-L)} | label only {sorted(L-set(fn))}")
    print("sizes",collections.Counter(Image.open(p).size for p in F.values()).most_common(5)); us=list(F)
    P=Parallel(n_jobs=2); c=os.path.join(H,"dup_features.npz"); au=sorted(glob.glob(os.path.join(D,"Augmented Dataset","*","images","*.jpg"))); rng=np.random.default_rng(0)
    st=lambda p:re.split(r"_(?:jpg|jpeg|png)",os.path.basename(p))[0]; au=[p for p in au if st(p) in F]; pk=[au[i] for i in rng.permutation(len(au))[:150]]; print("augmented copies with a known original",len(au))
    if not os.path.exists(c):
        Q=[pad(f) for f in P([delayed(feat)(F[u]) for u in us]+[delayed(feat)(F[u],True) for u in us]+[delayed(feat)(p) for p in pk])]; np.savez(c,k=np.array([q[0] for q in Q]),x=np.array([q[1] for q in Q]))
    Z=np.load(c); kp,X=Z["k"],Z["x"]; n=len(us); print("features ready",X.shape,flush=True)
    # every original against every later original, plain and mirrored; then each known copy against its own original (same screen)
    rows=[]; ctl=[]
    for a in range(n+len(pk)):
        ia=a if a<n else n+a; tg=[b for b in range(a+1,n)]+[n+b for b in range(a+1,n)] if a<n else [us.index(st(pk[a-n])),n+us.index(st(pk[a-n]))]; best=[]
        for q in range(0,len(tg),40):
            t=tg[q:q+40]; ok,m=counts(X[ia],X[t]); best+=[(int(ok[z].sum()),b,ok[z],m[z]) for z,b in enumerate(t)]
        if a<n: rows+=[[us[a],us[b%n],int(b>=n),w,inl(kp[ia],kp[b],o,m) if w>=14 else 0] for w,b,o,m in best]
        else:
            o0=us.index(st(pk[a-n])); same=[inl(kp[ia],kp[b],o,m) for w,b,o,m in best if b%n==o0 and w>=14]; ctl.append((os.path.basename(pk[a-n]),us[o0],max(same,default=0)))
        if a%40==0: print("done",a,flush=True)
    c=pd.DataFrame(ctl,columns=["file","orig","inliers"]); c.to_csv(os.path.join(H,"dup_control.csv"),index=False); print("control",c.inliers.describe(percentiles=[.02,.05,.1,.5]).round(1).to_dict())
    d=pd.DataFrame(rows,columns=["a","b","flipped","matches","inliers"]).sort_values(["inliers","matches"],ascending=False); d.head(500).to_csv(os.path.join(H,"dup_pairs.csv"),index=False); print(len(d)//2,"pairs; RANSAC run on",int((d.matches>=14).sum())); print(d.head(30).to_string(index=False)); print(d.matches.describe(percentiles=[.5,.99,.999]).to_dict())
    for t in(8,10,12,15,20,30): print("threshold",t,"control found %.3f"%(c.inliers>=t).mean(),"comparisons flagged",int((d.inliers>=t).sum()))
