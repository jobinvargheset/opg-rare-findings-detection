"""Repeat check on DENTEX (plan: DESIGN_SECOND_DATASET.md). Kaggle CPU; reads only the needed members of the Zenodo zip by HTTP range."""
import os
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[v]="1"   # one thread per process: speed only, same calculation
import io,sys,multiprocessing as mp,json,time,zipfile,collections,warnings,requests,numpy as np,pandas as pd; warnings.filterwarnings("ignore")
from PIL import Image,ImageOps,ImageEnhance; from joblib import Parallel,delayed
from skimage.feature import SIFT,match_descriptors; from skimage.measure import ransac; from skimage.transform import AffineTransform; from skimage.exposure import equalize_adapthist
from scipy.optimize import linear_sum_assignment
OUT="/kaggle/working"; IM="/kaggle/temp/dentex"; os.makedirs(IM,exist_ok=True); URL="https://zenodo.org/api/records/7812323/files/training_data.zip/content"; T0=time.time(); say=lambda *a:print(f"[{(time.time()-T0)/60:.1f} min]",*a,flush=True)
class Web(io.RawIOBase):
    def __init__(s): s.s=requests.Session(); r=s.s.get(URL,headers={"Range":"bytes=0-0"},timeout=60); r.raise_for_status(); assert r.status_code==206,r.status_code; s.n=int(r.headers["Content-Range"].split("/")[1]); s.p=0
    def seekable(s): return True
    def readable(s): return True
    def tell(s): return s.p
    def seek(s,o,w=0): s.p=o if w==0 else s.p+o if w==1 else s.n+o; return s.p
    def readinto(s,b):
        if s.p>=s.n: return 0
        e=min(s.n,s.p+len(b))-1
        for t in range(6):
            try:
                r=s.s.get(URL,headers={"Range":f"bytes={s.p}-{e}"},timeout=120)
                if r.status_code==206: d=r.content; b[:len(d)]=d; s.p+=len(d); return len(d)
                time.sleep(20*(t+1))
            except requests.RequestException: time.sleep(10*(t+1))
        raise IOError("Zenodo did not answer")
Z=zipfile.ZipFile(io.BufferedReader(Web(),buffer_size=4<<20)); N=Z.namelist(); say("members",len(N)); print(collections.Counter("/".join(n.split("/")[:-1]) for n in N).most_common(12))
J=[n for n in N if n.endswith(".json") and "disease" in n.lower()]; print("label files",J); L=json.loads(Z.read(J[0])); print({k:(len(v) if isinstance(v,list) else v) for k,v in L.items()}); CAT={c["id"]:c["name"] for c in L["categories_3"]}; print(CAT)
sub=[n for n in N if "disease" in n.lower() and n.lower().endswith((".png",".jpg",".jpeg")) and "unlabel" not in n.lower() and not os.path.basename(n).startswith(".")]; F={os.path.basename(n):n for n in sub}; ids={i["id"]:i["file_name"] for i in L["images"]}; assert set(ids.values())<=set(F),(len(ids),len(F)); us=sorted(ids.values()); say("labelled images",len(us))
for u in us:
    p=f"{IM}/{u}"
    if not os.path.exists(p): open(p,"wb").write(Z.read(F[u]))
say("images fetched",round(sum(os.path.getsize(f"{IM}/{u}") for u in us)/1e9,2),"GB")
BX=collections.defaultdict(list)
for a in L["annotations"]: x,y,w,h=a["bbox"]; BX[ids[a["image_id"]]].append((a["category_id_3"],x,y,x+w,y+h))
print("boxes",sum(map(len,BX.values())),collections.Counter(CAT[b[0]] for v in BX.values() for b in v)); S={u:Image.open(f"{IM}/{u}").size for u in us}; print("sizes",collections.Counter(S.values()).most_common(4))
Nk=500
def load(u,long=640):
    g=ImageOps.exif_transpose(Image.open(f"{IM}/{u}")).convert("L"); s=long/max(g.size); return g.resize((round(g.width*s),round(g.height*s)),Image.LANCZOS)
def alter(g,seed):
    r=np.random.default_rng(seed); w,h=g.size; c=r.uniform(.02,.08,4); g=g.crop((int(c[0]*w),int(c[1]*h),int(w-c[2]*w),int(h-c[3]*h))).rotate(r.uniform(-3,3),Image.BICUBIC,fillcolor=0); g=ImageEnhance.Contrast(g).enhance(r.uniform(.7,1.4)); g=ImageEnhance.Brightness(g).enhance(r.uniform(.7,1.3)); g=ImageOps.mirror(g) if seed%2 else g
    b=io.BytesIO(); g.save(b,"JPEG",quality=int(r.integers(40,81))); g=Image.open(b).convert("L"); s=640/max(g.size); return g.resize((round(g.width*s),round(g.height*s)),Image.LANCZOS)
def feat(u,flip=False,seed=None):
    g=load(u); g=alter(g,seed) if seed is not None else g; g=ImageOps.mirror(g) if flip else g; d=SIFT(upsampling=1)
    k,x=np.zeros((Nk,2)),np.zeros((Nk,128),np.float32)
    try: d.detect_and_extract(equalize_adapthist(np.asarray(g)/255.,clip_limit=.01))
    except RuntimeError: return k,x
    i=np.argsort(-d.sigmas)[:Nk]; q=d.descriptors[i].astype(np.float32); q/=np.linalg.norm(q,axis=1,keepdims=True)+1e-9; k[:len(i)]=d.keypoints[i]; x[:len(i)]=q; return k,x
ct=np.random.default_rng(0).permutation(len(us))[:100]; P=Parallel(n_jobs=os.cpu_count()); Q=P([delayed(feat)(u) for u in us]+[delayed(feat)(u,True) for u in us]+[delayed(feat)(us[c],False,int(i)) for i,c in enumerate(ct)]); K=np.array([q[0] for q in Q]); X=np.array([q[1] for q in Q]); n=len(us); say("features",X.shape)
def counts(a,Bk,r=.8):
    w=len(a); s=(a@Bk.reshape(-1,128).T).reshape(w,len(Bk),-1).transpose(1,0,2); t=np.partition(s,-2,axis=2)[:,:,-2:]; m2,m1=t[...,0],t[...,1]; j=s.argmax(2); back=s.argmax(1); mut=np.take_along_axis(back,j,1)==np.arange(w); return ((np.sqrt(np.maximum(0,2-2*m1))<r*np.sqrt(np.maximum(1e-9,2-2*m2)))&mut&(np.abs(a).sum(1)>0)),j
def inl(ka,kb,ok,j):
    if ok.sum()<6: return 0
    _,q=ransac((ka[ok],kb[j[ok]]),AffineTransform,min_samples=3,residual_threshold=6,max_trials=300,rng=0); return int(q.sum()) if q is not None else 0
def one(a):
    tg=[b for b in range(a+1,n)]+[n+b for b in range(a+1,n)] if a<n else [ct[a-n],n+ct[a-n]]; ia=a if a<n else n+a; o=[]
    for q in range(0,len(tg),40):
        t=tg[q:q+40]; ok,j=counts(X[ia],X[t])
        for z,b in enumerate(t):
            w=int(ok[z].sum()); o.append((a,int(b%n),int(b>=n),w,inl(K[ia],K[b],ok[z],j[z]) if w>=8 else 0))
    return o
R=[]
with mp.get_context("fork").Pool(os.cpu_count()) as pool:      # processes instead of threads; order kept by imap
    for q in pool.imap(one,range(n+len(ct)),chunksize=1):
        R.append(q)
        if len(R)%50==0: say("rows compared",len(R),"of",n+len(ct))
assert R[n]==one(n) and R[n-3]==one(n-3); say("pairs compared")
D=pd.DataFrame([r for q in R[:n] for r in q],columns=["a","b","mirrored","matches","inliers"]); C=np.array([max(r[4] for r in q) for q in R[n:]]); D["a"]=[us[i] for i in D.a]; D["b"]=[us[i] for i in D.b]; D=D.sort_values(["inliers","matches"],ascending=False)
D.head(600).to_csv(OUT+"/dentex_pairs.csv",index=False); print("control: share of 100 altered copies found at >=8:",(C>=8).mean(),"| lowest",sorted(C)[:8]); print("comparisons",len(D),"| inliers distribution",D.inliers.describe(percentiles=[.5,.99,.999,.9999]).to_dict()); print({t:int((D.inliers>=t).sum()) for t in (6,8,10,12,15,20,30,50)}); print(D.head(50).to_string(index=False))
# side-by-side sheets of the 60 best pairs, for looking at
top=D[D.inliers>=8].drop_duplicates(["a","b"]).head(60)
for s in range(0,len(top),12):
    sh=Image.new("L",(1300,12*170),255)
    for i,r in enumerate(top.iloc[s:s+12].itertuples()):
        for j,(u,f) in enumerate(((r.a,r.mirrored),(r.b,0))): g=load(u,340); g=ImageOps.mirror(g) if f else g; sh.paste(g,(10+j*360,i*170))
        from PIL import ImageDraw; ImageDraw.Draw(sh).text((740,i*170+60),f"{r.a} | {r.b} | mirrored {r.mirrored} | matches {r.matches} | consistent {r.inliers}",fill=0)
    sh.save(f"{OUT}/sheet_{s//12+1}.png")
# label agreement for candidate pairs (used only for pairs confirmed by eye)
def iou(p,q): x=max(0,min(p[2],q[2])-max(p[0],q[0]))*max(0,min(p[3],q[3])-max(p[1],q[1])); return x/((p[2]-p[0])*(p[3]-p[1])+(q[2]-q[0])*(q[3]-q[1])-x)
def fe8(g): d=SIFT(upsampling=1); d.detect_and_extract(equalize_adapthist(np.asarray(g)/255.,clip_limit=.01)); return d.keypoints[:,::-1],d.descriptors
A=[]
for r in top.itertuples():
    ga,gb=load(r.a,800),load(r.b,800); ka,da=fe8(ImageOps.mirror(ga) if r.mirrored else ga); kb,db=fe8(gb); q=match_descriptors(da,db,max_ratio=.8,cross_check=True)
    if len(q)<6: continue
    t,i=ransac((ka[q[:,0]],kb[q[:,1]]),AffineTransform,min_samples=3,residual_threshold=5,max_trials=3000,rng=0)
    if i is None: continue
    sa,sb=800/max(S[r.a]),800/max(S[r.b]); Pa=[]
    for c,*b in BX[r.a]:
        b=[v*sa for v in b]
        if r.mirrored: b=[ga.width-b[2],b[1],ga.width-b[0],b[3]]
        z=t(np.array([[b[0],b[1]],[b[2],b[1]],[b[2],b[3]],[b[0],b[3]]])); Pa.append((c,*z.min(0),*z.max(0)))
    Pb=[(c,*[v*sb for v in b]) for c,*b in BX[r.b]]; M=np.array([[iou(p[1:],q_[1:]) for q_ in Pb] for p in Pa]).reshape(len(Pa),len(Pb)); x,y=linear_sum_assignment(-M); m=[(i_,j_) for i_,j_ in zip(x,y) if M[i_,j_]>=.3]
    A.append(dict(a=r.a,b=r.b,inliers=int(i.sum()),boxes_a=len(Pa),boxes_b=len(Pb),same=[CAT[Pa[i_][0]] for i_,j_ in m if Pa[i_][0]==Pb[j_][0]],differ=[(CAT[Pa[i_][0]],CAT[Pb[j_][0]]) for i_,j_ in m if Pa[i_][0]!=Pb[j_][0]],only_a=[CAT[Pa[i_][0]] for i_ in range(len(Pa)) if i_ not in {z[0] for z in m}],only_b=[CAT[Pb[j_][0]] for j_ in range(len(Pb)) if j_ not in {z[1] for z in m}]))
json.dump(dict(labels=A,control=C.tolist(),n=len(us)),open(OUT+"/dentex_result.json","w"),indent=1); [print(x) for x in A[:40]]; say("finished")
