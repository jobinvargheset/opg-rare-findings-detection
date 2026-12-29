"""Post hoc analyses asked for by the reviews of 30 Dec 2026. No training: only stored detections, labels and plans are used. Program 1 (pandas, stored matches)."""
import os,json,glob,itertools,warnings; warnings.filterwarnings("ignore")
import numpy as np,pandas as pd; from PIL import Image,ImageOps
H=os.path.dirname(os.path.abspath(__file__)); R=os.path.dirname(H); S3=R+"/rerun3_partner_swap/results/results"; S4=R+"/rerun4_mosaic_pool/results/results"
O=glob.glob(R+"/dataset/unpacked/*/Dental OPG (Object Detection)/Original Dataset")[0]; jl=lambda p:json.load(open(p))
NM=["caries","infection","impacted","fractured","crown/root","healthy"]; G=[[str(x) for x in g] for g in jl(R+"/analysis/same_patient_groups.json")]; WHO={u:"/".join(sorted(g,key=int)) for g in G for u in g}
SEP={WHO[u] for u in("8","21","27","109")}; out={}
def lab(u,c={}):
    if u not in c: a=np.loadtxt(f"{O}/{u}.txt",ndmin=2); c[u]=a[:,:5] if a.size else np.zeros((0,5))
    return c[u]
def size(u,c={}):
    if u not in c: w,h=ImageOps.exif_transpose(Image.open(f"{O}/{u}.jpg")).size; s=min(1,1280/max(w,h)); c[u]=(round(w*s),round(h*s))
    return c[u]
cnt=lambda u:np.bincount(lab(u)[:,0].astype(int),minlength=6)
def signflip(d):
    d=np.asarray(d,float); S=np.array(list(itertools.product((1,-1),repeat=len(d))),np.int8); return float((abs(S@d/len(d))>=abs(d.mean())-1e-12).mean())
def boot(d): d=np.asarray(d,float); r=np.random.default_rng(0); return np.percentile(d[r.integers(0,len(d),(20000,len(d)))].mean(1),[2.5,97.5]).tolist()
def invert(d):
    """Exact 95% interval from the sign-flip test: its limits are means of subsets of the values."""
    d=np.asarray(d,float); n=len(d); k=int(.025*2**n)
    if k<1: return None
    B=((np.arange(1,2**n)[:,None]>>np.arange(n))&1).astype(np.int8) if n<=20 else None
    if B is None: return None
    m=np.sort((B@d)/B.sum(1)); return [float(m[k-1]),float(m[-k])]
def invert_mc(d,N=100000):
    d=np.asarray(d,float); S=np.random.default_rng(1).choice(np.array([1,-1],np.int8),(N,len(d))); a=S@d; b=S.sum(1); p=lambda t:(1+(abs(a-t*b)>=abs(d.sum()-t*len(d))-1e-9).sum())/(N+1); r=[]
    for s in(-1,1):
        lo,hi=d.mean(),d.mean()+s*8*d.std()/len(d)**.5
        for _ in range(40):
            m=(lo+hi)/2; lo,hi=(m,hi) if p(m)>.05 else (lo,m)
        r.append(float(lo))
    return r
# ---------- partner swap: one row per reference box
D=jl(S3+"/draws.json"); rows=[]
for dx,A in D.items():
    par=dict(zip(A["index"],A["partner"]))
    for c in "PU":
        p=pd.read_csv(f"{S3}/runs/S_{c}_{dx}/preds.csv.gz",dtype={"img":str}); q=p[(p.conf>=.25)&(p.tp==1)]
        for u in A["index"]+A["control"]:
            W,Hh=size(u); g=q[q.img==u]
            for i,(k,x,y,w,h) in enumerate(lab(u)):
                b=np.array([(x-w/2)*W,(y-h/2)*Hh,(x+w/2)*W,(y+h/2)*Hh]); z=g[g.cls==k]; hit=len(z) and (abs(z[["gx0","gy0","gx1","gy1"]].values-b).sum(1)<8).any()
                rows.append((c,*dx.split("_"),"index" if u in par else "control",WHO.get(u,u),u,i,int(k),int(bool(hit)),bool(u in par and cnt(par[u])[int(k)])))
T=pd.DataFrame(rows,columns="cond draw dir role patient img box cls found sameclass".split()); F=T[(T.role=="index")&(T.cls!=5)]
def pdiff(t,by=("dir",)):
    s=t.groupby(["patient","dir","draw","cond"]).found.mean().unstack("cond").dropna(); return (s.P-s.U).groupby(["patient","dir"]).mean().groupby("patient").mean()
def one(t):
    d=pdiff(t); s=t.groupby("cond").found.agg(["sum","count"]); return dict(patients=len(d),diff=d.mean(),boot=boot(d),inv=invert(d) if len(d)<=20 else invert_mc(d),p=signflip(d) if len(d)<=20 else None,U=s.loc["U"].tolist(),P=s.loc["P"].tolist(),each=d.round(3).to_dict())
P3={WHO["68"],WHO["70"],WHO["73"]}; cop=F[~F.patient.isin(SEP)]
out["swap"]={"primary":one(F),"same_class":one(F[F.sameclass]),"class_not":one(F[~F.sameclass]),"copies":one(cop),"separate":one(F[F.patient.isin(SEP)]),"no_crown":one(F[F.cls!=4]),"control":one(T[(T.role=="control")&(T.cls!=5)]),"without_68_70_73":one(F[~F.patient.isin(P3)]),"only_68_70_73":one(F[F.patient.isin(P3)])}
out["swap_by_draw"]={d:float(pdiff(g).mean()) for d,g in F.groupby("draw")}; out["swap_by_dir"]={d:[float(pdiff(g).mean()),int(g.patient.nunique())] for d,g in F.groupby("dir")}
out["boxes_per_class"]={k:np.mean([sum(cnt(u) for u in A[k]) for A in D.values()],0).round(2).tolist() for k in("partner","unrelated")}
# ---------- same place and class for copies
PL=jl(H+"/places.json"); F2=cop.copy(); F2["place"]=[PL[f"{u}|{b}"] for u,b in zip(F2.img,F2.box)]; out["place"]={k:one(g) for k,g in F2.groupby("place")}; out["place_vs_class"]={f"{a}|{b}":int(n) for (a,b),n in F2.drop_duplicates(["img","box"]).groupby(["place","sameclass"]).size().items()}
out["place_by_class"]={f"{a}|{NM[k]}|{c}":g.found.agg(["sum","count"]).tolist() for (a,k,c),g in F2.groupby(["place","cls","cond"])}; out["place_boxes_per_patient"]={k:g.drop_duplicates(["img","box"]).groupby("patient").size().to_dict() for k,g in F2.groupby("place")}
# ---------- mosaic
M=jl(S4+"/mosaic_results.json")["metrics"]; TE="20 53 55 76 77 79 84 104 106 127 143 146 150 157 160 166 202 208 209 217 227 228 241".split(); kn={"Caries":0,"Infection":1,"Impacted teeth":2,"BDC-BDR":4,"Healthy Teeth":5}
out["mosaic_ap"]={NM[k]:dict(boxes=int(sum(cnt(u)[k] for u in TE)),images=int(sum(cnt(u)[k]>0 for u in TE)),**{c:[float(f([v["best"]["ap50_by_class"][n] for j,v in M.items() if j.startswith(c)])) for f in(np.mean,min,max)] for c in("TRAIN","ALL")}) for n,k in kn.items()}
out["mosaic_map_pairs"]={j[4:]:[M["TRAIN_"+j[4:]]["best"]["map50"],v["best"]["map50"]] for j,v in M.items() if j.startswith("ALL")}
r=[]
for j in M:
    c,m,b=j.split("_"); q=pd.read_csv(f"{S4}/runs/{j}/preds_best.csv.gz",dtype={"img":str}); q=q[(q.conf>=.25)&(q.tp==1)]
    for u in TE:
        for k in range(6):
            if cnt(u)[k]: r.append((c,m,b,u,k,cnt(u)[k],int(((q.img==u)&(q.cls==k)).sum())))
Q=pd.DataFrame(r,columns="cond model build img cls boxes found".split()); QF=Q[Q.cls!=5]
def md(t): s=t.groupby(["img","model","build","cond"])[["boxes","found"]].sum(); s=(s.found/s.boxes).unstack("cond"); return (s.ALL-s.TRAIN).groupby("img").mean()
d=md(QF); out["mosaic"]=dict(n=len(d),diff=d.mean(),boot=boot(d),inv=invert(d)); out["mosaic_by_build"]={b:float(md(g).mean()) for b,g in QF.groupby("build")}; out["mosaic_by_model_build"]={f"{m}_{b}":float(md(g).mean()) for (m,b),g in QF.groupby(["model","build"])}
out["mosaic_found_by_class"]={f"{NM[k]}|{c}":g[["found","boxes"]].sum().tolist() for (k,c),g in Q.groupby(["cls","cond"])}
# ---------- Holm
t=pd.read_csv(R+"/rerun2_patient_grouped/results/primary_tests.csv"); out["primary_tests_columns"]=t.to_dict("records")
# ---------- rare findings, all 45 models of both runs
fold={"run1":(R+"/results/results/runs",jl(R+"/results/results/folds.json"))}
def rare(base,folds):
    z=[]
    for f in sorted(glob.glob(base+"/*/preds_test.csv.gz")):
        a,rp,fo=os.path.basename(os.path.dirname(f)).split("_"); q=pd.read_csv(f,dtype={"img":str}); q=q[(q.conf>=.25)&(q.tp==1)&q.cls.isin([1,3])]; F_=folds[rp[1:]][fo[1:]]; dev=set(F_["train"])|set(F_["val"])
        for u,k in zip(q.img,q.cls): z.append((a,WHO.get(u,u),u,k,bool(u in WHO and any(WHO.get(v)==WHO[u] for v in dev)),bool(u in WHO and any(WHO.get(v)==WHO[u] and cnt(v)[k] for v in dev))))
    z=pd.DataFrame(z,columns="arm patient img cls dev dev_same".split()); a=z[z.arm.isin(["A1","A7"])]; return dict(models=len(glob.glob(base+"/*/preds_test.csv.gz")),total=len(z),dev=int(z.dev.sum()),dev_same=int(z.dev_same.sum()),by_patient=z[z.dev].patient.value_counts().to_dict(),by_arm=z.groupby("arm").size().to_dict())
out["rare_run1"]=rare(*fold["run1"])
json.dump(out,open(H+"/extra_results.json","w"),indent=1,default=float); print(json.dumps(out,indent=None,default=lambda v:round(float(v),4)))
out["place_not_agreed"]=one(F2[F2.place!="same place, same class"]); json.dump(out,open(H+"/extra_results.json","w"),indent=1,default=float); print("\nNOT AGREED",out["place_not_agreed"])
