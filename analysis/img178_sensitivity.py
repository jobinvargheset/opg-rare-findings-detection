"""Post hoc: image 178 has findings but its label file is missing in the public data, so the run scored it as empty.
Recompute AP@0.5 from saved detections (conf >= 0.05) with and without it, and D-ECE likewise."""
import os,glob,json,math,numpy as np,pandas as pd
from scipy import stats
H=os.path.dirname(os.path.abspath(__file__)); R=os.path.join(H,"..","results","results"); O=os.path.join(H,"..","dataset","unpacked","Dental OPG XRAY Dataset","Dental OPG (Object Detection)","Original Dataset")
fo=json.load(open(os.path.join(R,"folds.json"))); G={}
for p in glob.glob(os.path.join(O,"*.txt")): G[os.path.basename(p)[:-4]]=[int(float(l.split()[0])) for l in open(p) if l.strip()]
def ap(c,t,n):
    o=np.argsort(-c,kind="stable"); tp=t[o].cumsum(); r=tp/n; p=tp/np.arange(1,len(o)+1); r=np.r_[0,r,r[-1] if len(r) else 0,1]; p=np.r_[1,p,0,0]; p=np.maximum.accumulate(p[::-1])[::-1]
    x=np.linspace(0,1,101); return np.trapezoid(np.interp(x,r,p),x) if hasattr(np,"trapezoid") else np.trapz(np.interp(x,r,p),x)
def dece(c,t,b=10):
    i=np.minimum((c*b).astype(int),b-1); return sum((i==k).mean()*abs(t[i==k].mean()-c[i==k].mean()) for k in range(b) if (i==k).any())
ref=pd.read_csv(os.path.join(R,"per_run.csv")).set_index("job"); out=[]
for p in glob.glob(os.path.join(R,"runs","*","preds_test.csv.gz")):
    j=os.path.basename(os.path.dirname(p)); a,r,f=j.split("_"); F=fo[r[1:]][f[1:]]; d=pd.read_csv(p); d["img"]=d.img.astype(str); g=[c for u in F["test"] for c in G.get(u,[])]
    role=[s for s in("train","val","test") if "178" in F[s]][0]; row=dict(job=j,arm=a,rep=int(r[1:]),fold=int(f[1:]),role178=role,n178=int((d.img=="178").sum()),n178_025=int(((d.img=="178")&(d.conf>=.25)).sum()))
    for nm,q in(("all",d),("no178",d[d.img!="178"])):
        A={c:ap(q[q.cls==c].conf.values,q[q.cls==c].tp.values,g.count(c)) if g.count(c) else np.nan for c in range(6)}
        row["map_"+nm]=np.nanmean(list(A.values())); row["rare_"+nm]=np.nanmean([A[1],A[3]]); row["db_"+nm]=dece(q.conf.values,q.tp.values); row["da_"+nm]=dece(q.conf_T.values,q.tp.values)
    row["map_ref"]=ref.map50[j]; row["rare_ref"]=ref.rare_ap50[j]; out.append(row)
D=pd.DataFrame(out).sort_values("job"); D.to_csv(os.path.join(H,"img178_sensitivity.csv"),index=False)
print("own AP vs run mAP: mean diff %.4f max abs %.4f"%((D.map_all-D.map_ref).mean(),(D.map_all-D.map_ref).abs().max()),"corr %.4f"%D[["map_all","map_ref"]].corr().iloc[0,1])
print(D.groupby("role178").size().to_dict()); t=D[D.role178=="test"]; print(t[["job","n178","n178_025","map_all","map_no178","rare_all","rare_no178","db_all","db_no178"]].round(4).to_string(index=False))
P=lambda a,c:D[D.arm==a].set_index(["rep","fold"])[c]
def T(x): n=len(x); m=x.mean(); s=x.std(ddof=1)/math.sqrt(n); q=stats.t.ppf(.975,n-1); return "%.4f (%.4f to %.4f) p=%.3f"%(m,m-q*s,m+q*s,2*stats.t.sf(abs(m/s),n-1))
for nm in("all","no178"):
    print(nm,"P1",T(P("A7","map_"+nm)-P("A2","map_"+nm)),"| P2",T(P("A7","rare_"+nm)-P("A2","rare_"+nm)),"| P3",T(P("A2","da_"+nm)-P("A2","db_"+nm)))
pc=D.copy(); keep=D.role178!="train"; print("folds where 178 was not in training:",sorted(set(zip(D[keep].rep,D[keep].fold))))
o=[]
for p in glob.glob(os.path.join(R,"runs","A[27]_*","preds_test.csv.gz")):
    d=pd.read_csv(p); x=d[(d.img.astype(str)=="178")&(d.conf>=.25)]; 
    if len(x): print(os.path.basename(os.path.dirname(p)),x.groupby("cls").size().to_dict())
