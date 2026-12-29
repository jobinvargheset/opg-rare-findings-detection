"""Program 2: confirms extra_analyses.py. Detections are matched again from coordinates (plain Python); intervals use exact fractions; copies are aligned with ORB points and a similarity transform; boxes are paired greedily. Run with Anaconda Python."""
import csv,gzip,glob,io,json,os,itertools,collections,random,warnings; warnings.filterwarnings("ignore")
from fractions import Fraction as Fr; from PIL import Image,ImageOps; import numpy as np
from skimage.feature import ORB,match_descriptors; from skimage.measure import ransac; from skimage.transform import SimilarityTransform; from skimage.exposure import equalize_adapthist
H=os.path.dirname(os.path.abspath(__file__)); R=os.path.dirname(H); O=glob.glob(R+"/dataset/unpacked/*/Dental OPG (Object Detection)/Original Dataset")[0]; S3=R+"/rerun3_partner_swap/results/results/"; S4=R+"/rerun4_mosaic_pool/results/results/"
P=[("65","128"),("67","130"),("86","102"),("70","87"),("68","85"),("73","94"),("79","134"),("139","229"),("80","97"),("71","90"),("72","91"),("44","185"),("109","114"),("27","31"),("8","56"),("21","43")]; who={i:p[0] for p in P for i in p}; sep={"109","27","8","21"}
C1={}; C2={}
def dim(u):
    if u not in C1: C1[u]=ImageOps.exif_transpose(Image.open(f"{O}/{u}.jpg")).size
    return C1[u]
def L(u,wh):
    if (u,wh) not in C2: C2[u,wh]=[(int(c),(x-a/2)*wh[0],(y-b/2)*wh[1],(x+a/2)*wh[0],(y+b/2)*wh[1]) for c,x,y,a,b in (map(float,l.split()[:5]) for l in open(f"{O}/{u}.txt") if l.strip())]
    return C2[u,wh]
def iou(a,b): i=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1])); return i/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-i) if i else 0
def read(f,cut):
    q=collections.defaultdict(list)
    for r in csv.DictReader(io.TextIOWrapper(gzip.open(f))):
        if float(r["conf"])>=cut: q[r["img"],int(r["cls"])].append((float(r["conf"]),*(float(r[k]) for k in("x0","y0","x1","y1"))))
    return q
def match(q,u,k,B):
    """B: boxes of class k. Returns the found boxes and the detections as (score, right)."""
    used=set(); z=[]
    for p in sorted(q[u,k],reverse=True):
        m=max(((iou(p[1:],b[1:]),i) for i,b in B if i not in used),default=(0,0)); ok=m[0]>=.5; z.append((p[0],ok)); used|={m[1]} if ok else set()
    return used,z
def pval(d,t=Fr(0)):
    e=[x-t for x in d]; o=abs(sum(e)); return Fr(sum(abs(sum(a if s else -a for a,s in zip(e,v)))>=o for v in itertools.product((0,1),repeat=len(d))),2**len(d))
def interval(d):
    """Exact limits: the outermost subset means at which the two-sided sign-flip p value is still above 0.05."""
    if len(d)<6: return None
    den=1
    for x in d: den=den*x.denominator//__import__("math").gcd(den,x.denominator)
    v=[int(x*den) for x in d]; m=sorted({Fr(sum(c),len(c)) for n in range(1,len(v)+1) for c in itertools.combinations(v,n)}); w=[Fr(x) for x in v]
    f=lambda i:pval(w,m[i])>Fr(1,20); lo,hi=0,min(range(len(m)),key=lambda i:abs(m[i]-sum(w)/len(w)))
    while lo<hi:
        c=(lo+hi)//2; lo,hi=(lo,c) if f(c) else (c+1,hi)
    a=m[lo]; lo,hi=min(range(len(m)),key=lambda i:abs(m[i]-sum(w)/len(w))),len(m)-1
    while lo<hi:
        c=(lo+hi+1)//2; lo,hi=(c,hi) if f(c) else (lo,c-1)
    return a/den,m[lo]/den
# ---- places, second alignment
def pts(u,mir):
    g=ImageOps.exif_transpose(Image.open(f"{O}/{u}.jpg")).convert("L"); s=1000/max(g.size); g=g.resize((round(g.width*s),round(g.height*s))); g=ImageOps.mirror(g) if mir else g; d=ORB(n_keypoints=2500,fast_threshold=.03); d.detect_and_extract(equalize_adapthist(np.asarray(g)/255.)); return d.keypoints[:,::-1],d.descriptors,g.size
place={}
for a,b in P[:12]:
    kb,db,sb=pts(b,False); best=(0,)
    for mir in(False,True):
        ka,da,sa=pts(a,mir); m=match_descriptors(da,db,max_ratio=.85,cross_check=True)
        t,i=ransac((ka[m[:,0]],kb[m[:,1]]),SimilarityTransform,min_samples=2,residual_threshold=6,max_trials=4000,rng=1)
        if i is not None and i.sum()>best[0]: best=(int(i.sum()),t,mir,sa)
    n,t,mir,sa=best; A=[]
    for c,x0,y0,x1,y1 in L(a,sa):
        if mir: x0,x1=sa[0]-x1,sa[0]-x0
        z=t(np.array([[x0,y0],[x1,y0],[x1,y1],[x0,y1]])); A.append((c,*z.min(0),*z.max(0)))
    B=L(b,sb); pr={}; 
    for v,i,j in sorted(((iou(p[1:],q[1:]),i,j) for i,p in enumerate(A) for j,q in enumerate(B)),reverse=True):
        if v>=.3 and i not in pr and j not in pr.values(): pr[i]=j
    inv={j:i for i,j in pr.items()}
    for u,X,Y,m_ in((a,A,B,pr),(b,B,A,inv)):
        for i,x in enumerate(X):
            if x[0]!=5: place[f"{u}|{i}"]="not marked" if i not in m_ else "same place, same class" if Y[m_[i]][0]==x[0] else "same place, other class"
old=json.load(open(H+"/places.json")); out={"places agree":f"{sum(old[k]==place.get(k) for k in old)} of {len(old)}","places differ":{k:(old[k],place.get(k)) for k in old if old[k]!=place.get(k)}}
# ---- partner swap
D=json.load(open(S3+"draws.json")); S=collections.defaultdict(lambda:collections.defaultdict(list)); T=collections.Counter(); boxn={k:[0]*6 for k in("partner","unrelated")}
for (d,x) in itertools.product(range(10),(0,1)):
    A=D[f"d{d}_x{x}"]; par=dict(zip(A["index"],A["partner"])); f={}
    for k in boxn:
        for u in A[k]:
            for b in L(u,(1,1)): boxn[k][b[0]]+=1
    for c in "UP":
        q=read(f"{S3}runs/S_{c}_d{d}_x{x}/preds.csv.gz",.25)
        for u in A["index"]:
            w,h=dim(u); s=min(1,1280/max(w,h)); B=list(enumerate(L(u,(round(w*s),round(h*s))))); hit=set()
            for k in range(5): hit|=match(q,u,k,[z for z in B if z[1][0]==k])[0]
            has={b[0] for b in L(par[u],(1,1))}; g=who[u]
            for i,b in B:
                if b[0]==5: continue
                tags=["primary","same_class" if b[0] in has else "class_not","separate" if g in sep else "copies"]+(["no_crown"] if b[0]!=4 else [])+(["without_68_70_73"] if g not in("68","70","73") else [])+([place[f"{u}|{i}"],"unmarked or other" if place[f"{u}|{i}"]!="same place, same class" else "agreed"] if g not in sep else [])
                for t in tags: f.setdefault((t,u),{}).setdefault(c,[]).append(i in hit); T[t,c,"found"]+=i in hit; T[t,c,"boxes"]+=1
    for (t,u),v in f.items(): S[t][who[u],x].append(Fr(sum(v["P"]),len(v["P"]))-Fr(sum(v["U"]),len(v["U"])))
for t,s in S.items():
    pt=collections.defaultdict(list); [pt[g].append(sum(v)/len(v)) for (g,_),v in s.items()]; m=[sum(v)/len(v) for v in pt.values()]; iv=interval(m); out[t]=dict(n=len(m),diff=float(sum(m)/len(m)),p=float(pval(m)),interval=None if iv is None else [str(z) +" = %.5f"%float(z) for z in iv],U=(T[t,"U","found"],T[t,"U","boxes"]),P=(T[t,"P","found"],T[t,"P","boxes"]))
out["boxes_per_class"]={k:[v/20 for v in z] for k,z in boxn.items()}
# ---- mosaic: AP by class (area under the envelope), from the stored detections
TE="20 53 55 76 77 79 84 104 106 127 143 146 150 157 160 166 202 208 209 217 227 228 241".split(); ap=collections.defaultdict(list); fnd=collections.Counter(); per=collections.defaultdict(list)
for f in sorted(glob.glob(S4+"runs/*/preds_best.csv.gz")):
    j=os.path.basename(os.path.dirname(f)); c=j.split("_")[0]; q=read(f,0); im={}
    for k in(0,1,2,4,5):
        Z=[]; n=0
        for u in TE:
            w,h=dim(u); s=640/w if False else min(1,1280/max(w,h)); B=[z for z in enumerate(L(u,(round(w*s),round(h*s)))) if z[1][0]==k]; n+=len(B); used,z=match(q,u,k,B); Z+=z; r=sum(ok and s_>=.25 for s_,ok in z); fnd[k,c]+=r; fnd[k,c,"n"]+=len(B)
            if k!=5 and B: v=im.setdefault(u,[0,0]); v[0]+=r; v[1]+=len(B)
        Z.sort(key=lambda t:-t[0]); tp=0; pts_=[]
        for i,(s_,ok) in enumerate(Z,1): tp+=ok; pts_.append((tp/n,tp/i))
        env=0; a=0; last=pts_[-1][0] if pts_ else 0
        for i in range(len(pts_)-1,-1,-1): env=max(env,pts_[i][1]); a+=(pts_[i][0]-(pts_[i-1][0] if i else 0))*env
        ap[k,c].append(a)
    for u,(r,n) in im.items(): per[u,c].append(r/n)
out["AP"]={f"{k}|{c}":[round(sum(v)/6,3),round(min(v),3),round(max(v),3)] for (k,c),v in ap.items()}; out["mosaic found"]={f"{k}|{c}":(fnd[k,c],fnd[k,c,"n"]) for k in(0,1,2,4,5) for c in("TRAIN","ALL")}
out["mosaic diff"]=sum(sum(per[u,"ALL"])/6-sum(per[u,"TRAIN"])/6 for u in {k[0] for k in per})/len({k[0] for k in per})
# ---- first and second run: rare findings over all 45 models, and the baseline by class
for nm,base in(("run1",R+"/results/results/"),("run2",R+"/rerun2_patient_grouped/results/")):
    fo=json.load(open(base+"folds.json")); z=collections.Counter(); pc=collections.Counter()
    for f in glob.glob(base+"runs/*/preds_test.csv.gz"):
        a,r,k=os.path.basename(os.path.dirname(f)).split("_"); Q=fo[r[1:]][k[1:]]; dev=set(Q["train"])|set(Q["val"]); q=read(f,.25); z["models"]+=1
        for u in Q["test"]:
            if not os.path.exists(f"{O}/{u}.txt"): continue
            w,h=dim(u); s=min(1,1280/max(w,h)); B=list(enumerate(L(u,(round(w*s),round(h*s)))))
            for c in range(6):
                e=[b for b in B if b[1][0]==c]; hit=match(q,u,c,e)[0]
                if a=="A2": pc[c,"found"]+=len(hit); pc[c,"boxes"]+=len(e)
                if c in(1,3) and hit:
                    o=[v for v in dev if u in who and who.get(v,"82" if v=="82" else None)==who[u] or (v=="82" and who.get(u)=="65")]; z["all"]+=len(hit); z["patient in development"]+=len(hit)*bool(o); z["same finding there"]+=len(hit)*any(b[0]==c for v in o for b in L(v,(1,1))); z["by "+who.get(u,"single")]+=len(hit); z["A2A7"]+=len(hit)*(a in("A2","A7")); z["A2A7 dev"]+=len(hit)*(a in("A2","A7") and bool(o)); z["A2A7 by "+who.get(u,"single")]+=len(hit)*(a in("A2","A7"))
    out[nm]=dict(z); out[nm+" baseline by class"]={c:(pc[c,"found"],pc[c,"boxes"]) for c in range(6)}
def holm(p):
    o=sorted(p,key=p.get); r={}; m=0
    for i,k in enumerate(o): m=max(m,min(1,p[k]*(len(p)-i))); r[k]=round(m,5)
    return r
t={r["id"]:float(r["p_primary"]) for r in csv.DictReader(open(R+"/rerun2_patient_grouped/results/primary_tests.csv"))}; new={"swap":out["primary"]["p"],"mosaic":7.62939453125e-06}; out["Holm two"]=holm(new); out["Holm six"]=holm({**t,**new})
json.dump(out,open(H+"/second_program_results.json","w"),indent=1,default=str)
for k,v in out.items(): print(k,v)
