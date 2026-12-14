"""Independent recomputation of the Paper 11 rerun from raw run files. Class names corrected (see CLASS_MAP)."""
import glob, json, os, math
import numpy as np, pandas as pd
from scipy import stats
H=os.path.dirname(os.path.abspath(__file__)); R=os.path.join(H,"..","results","results")
# Labels in the run were an alphabetical guess. Correct names: images per id match the dataset record
# (Mendeley 10.17632/c4hhrkxytw.4: healthy 223, caries 119, impacted 87, BDC/BDR 52, infection 23, fractured 13).
OLD=["BDC-BDR","Caries","Fractured Teeth","Healthy Teeth","Impacted teeth","Infection"]
NEW=["Caries","Infection","Impacted tooth","Fractured tooth","Broken-down crown/root","Healthy teeth"]
CLASS_MAP=dict(zip(OLD,NEW)); N_INST=dict(zip(NEW,[194,37,196,14,97,651])); RARE=["Fractured tooth","Infection"]
recs=[json.load(open(p)) for p in glob.glob(os.path.join(R,"runs","*","metrics.json"))]
print("metrics files",len(recs)); df=pd.DataFrame([{k:v for k,v in r.items() if not isinstance(v,dict)} for r in recs])
ref=pd.read_csv(os.path.join(R,"per_run.csv")); m=df.merge(ref,on="job",suffixes=("","_r"))
print("max |metrics.json - per_run.csv| mAP:",(m.map50-m.map50_r).abs().max())
df=ref
def dece(c,t,b=10):
    i=np.minimum((c*b).astype(int),b-1); return sum((i==k).mean()*abs(t[i==k].mean()-c[i==k].mean()) for k in range(b) if (i==k).any())
P={}
for p in glob.glob(os.path.join(R,"runs","*","preds_test.csv.gz")):
    P[os.path.basename(os.path.dirname(p))]=pd.read_csv(p)
chk=max(max(abs(dece(d.conf.values,d.tp.values)-df.set_index("job").dece_before[j]),abs(dece(d.conf_T.values,d.tp.values)-df.set_index("job").dece_after[j])) for j,d in P.items())
print("preds files",len(P),"max D-ECE recompute error",chk)
def cmp(a,b,col,reps):
    x=df[(df.arm==a)&df.rep.isin(reps)].set_index(["rep","fold"])[col]; y=df[(df.arm==b)&df.rep.isin(reps)].set_index(["rep","fold"])[col]
    return test((x-y).dropna().values)
def test(d):
    n=len(d); t=d.mean()/(d.std(ddof=1)/math.sqrt(n)); p=2*stats.t.sf(abs(t),n-1); q=stats.t.ppf(.975,n-1)
    se=d.std(ddof=1)*math.sqrt(1/n+0.25); tc=d.mean()/se     # Nadeau-Bengio, n_test/n_train = 1/4
    return dict(n=n,diff=d.mean(),lo=d.mean()-q*d.std(ddof=1)/math.sqrt(n),hi=d.mean()+q*d.std(ddof=1)/math.sqrt(n),p=p,lo_c=d.mean()-q*se,hi_c=d.mean()+q*se,p_corr=2*stats.t.sf(abs(tc),n-1),p_w=stats.wilcoxon(d).pvalue)
a2=df[df.arm=="A2"]; res={"P1":cmp("A7","A2","map50",[0,1]),"P2":cmp("A7","A2","rare_ap50",[0,1]),"P3":test((a2.dece_after-a2.dece_before).values),
 "A7_dece":test((df[df.arm=="A7"].dece_after-df[df.arm=="A7"].dece_before).values),"A2_tta":test((a2.tta_map50-a2.map50).values)}
for k,v in res.items(): print(k,{a:round(b,4) for a,b in v.items()})
# P4 and the random control
rows=[]
for a in ("A2","A7"):
    for f in range(5):
        j=f"{a}_r0_f{f}"; d=pd.read_csv(os.path.join(R,"runs",j,"dras.csv")); q=P[j]; q=q[(q.tp==1)&(q.conf>=.25)]
        d=d.merge(q[["img","cls","conf","x0","y0","x1","y1","gx0","gy0","gx1","gy1"]],on=["img","cls","conf"],how="left"); d["arm"]=a; rows.append(d)
D=pd.concat(rows)
def iou(A,B):
    w=np.clip(np.minimum(A[:,2],B[:,2])-np.maximum(A[:,0],B[:,0]),0,None)*np.clip(np.minimum(A[:,3],B[:,3])-np.maximum(A[:,1],B[:,1]),0,None)
    ar=lambda X:(X[:,2]-X[:,0])*(X[:,3]-X[:,1]); return w/(ar(A)+ar(B)-w)
b=D[["x0","y0","x1","y1"]].values; g=D[["gx0","gy0","gx1","gy1"]].values; c=(b[:,:2]+b[:,2:])/2; w=b[:,2:]-b[:,:2]
D["window"]=iou(np.hstack([np.clip(c-w,0,None),c+w]),g)
print(D.groupby("arm")[["dras_eigencam","dras_random","window"]].mean().round(3), D.groupby("arm").size().to_dict())
A=D[D.arm=="A2"]; dif=A.dras_eigencam-A.dras_random; print("P4 wilcoxon",stats.wilcoxon(dif).pvalue,"mean",dif.mean())
rng=np.random.default_rng(0); grp=[x.values for _,x in dif.groupby(A.img.astype(str))]
bs=[np.concatenate([grp[i] for i in rng.integers(len(grp),size=len(grp))]).mean() for _ in range(5000)]; print("cluster boot CI",np.percentile(bs,[2.5,97.5]),len(grp))
print("DRAS by class A2:\n",A.assign(c=[NEW[i] for i in A.cls]).groupby("c")[["dras_eigencam","dras_random"]].agg(["mean","size"]).round(3))
# operating point, out-of-fold over all 231 images
op=[]
for j,d in P.items():
    a,r,f=j.split("_"); x=d[d.conf>=.25]
    for i,nm in enumerate(NEW): op.append((a,r,nm,((x.cls==i)&(x.tp==1)).sum(),((x.cls==i)&(x.tp==0)).sum()))
o=pd.DataFrame(op,columns=["arm","rep","cls","tp","fp"]).groupby(["arm","rep","cls"]).sum().reset_index(); o["sens"]=o.tp/o.cls.map(N_INST); o["ppv"]=o.tp/(o.tp+o.fp)
o.to_csv(os.path.join(H,"operating_point_conf025.csv"),index=False); print(o[o.arm.isin(["A2","A7"])].round(3).to_string())
pc=pd.read_csv(os.path.join(R,"per_class.csv")); pc["cls"]=pc.cls.map(CLASS_MAP); pc.to_csv(os.path.join(H,"per_class_corrected.csv"),index=False)
print(pc.pivot_table(index="arm",columns="cls",values="ap50",aggfunc=["mean","std"]).round(3).to_string()); json.dump(res,open(os.path.join(H,"stats.json"),"w"),indent=1)
D.to_csv(os.path.join(H,"dras_all.csv"),index=False)
