"""Rerun 2 (patient-grouped folds): independent recomputation from the raw run files, plus the planned one-radiograph-per-patient
rescoring (DESIGN_GROUPED.md) and the post hoc analyses already used for rerun 1."""
import glob,json,os,math,numpy as np,pandas as pd
from scipy import stats
H=os.path.dirname(os.path.abspath(__file__)); R=os.path.join(H,"..","results")
O=os.path.join(H,"..","..","dataset","unpacked","Dental OPG XRAY Dataset","Dental OPG (Object Detection)","Original Dataset")
NEW=["Caries","Infection","Impacted tooth","Fractured tooth","Broken-down crown/root","Healthy teeth"]
CM={"Caries":NEW[0],"Infection":NEW[1],"Impacted teeth":NEW[2],"Fractured Teeth":NEW[3],"BDC-BDR":NEW[4],"Healthy Teeth":NEW[5]}
GR=json.load(open(os.path.join(H,"..","..","analysis","same_patient_groups.json"))); gid={str(u):f"g{i}" for i,q in enumerate(GR) for u in q}; pat=lambda u:gid.get(u,u)
fo=json.load(open(os.path.join(R,"folds.json"))); G={os.path.basename(p)[:-4]:[int(float(l.split()[0])) for l in open(p) if l.strip()] for p in glob.glob(os.path.join(O,"*.txt"))}
# folds, checked again from the saved file
al=None
for r in fo:
    t=[u for f in fo[r] for u in fo[r][f]["test"]]; assert len(t)==len(set(t))==230 and "178" not in t
    for f in fo[r]:
        s=[{pat(str(u)) for u in fo[r][f][k]} for k in ("train","val","test")]; assert not(s[0]&s[1] or s[0]&s[2] or s[1]&s[2]),(r,f)
U=sorted(t); NI=[sum(G[u].count(c) for u in U) for c in range(6)]; NR=[sum(c in G[u] for u in U) for c in range(6)]
print("folds ok | patients",len({pat(u) for u in U}),"| boxes",sum(NI),dict(zip(NEW,zip(NI,NR))))
df=pd.read_csv(os.path.join(R,"per_run.csv")); js={json.load(open(p))["job"]:json.load(open(p)) for p in glob.glob(os.path.join(R,"runs","*","metrics.json"))}
print("runs",len(js),"max |metrics-per_run|",max(abs(js[j]["map50"]-v) for j,v in zip(df.job,df.map50)))
def dece(c,t,b=10):
    i=np.minimum((c*b).astype(int),b-1); return sum((i==k).mean()*abs(t[i==k].mean()-c[i==k].mean()) for k in range(b) if (i==k).any())
P={os.path.basename(os.path.dirname(p)):pd.read_csv(p,dtype={"img":str}) for p in glob.glob(os.path.join(R,"runs","*","preds_test.csv.gz"))}
I=df.set_index("job"); print("max D-ECE recompute error",max(max(abs(dece(d.conf.values,d.tp.values)-I.dece_before[j]),abs(dece(d.conf_T.values,d.tp.values)-I.dece_after[j])) for j,d in P.items()))
def test(d):
    d=np.asarray(d,float); n=len(d); s=d.std(ddof=1); q=stats.t.ppf(.975,n-1); se=s/math.sqrt(n); sc=s*math.sqrt(1/n+.25); p=lambda z:2*stats.t.sf(abs(d.mean()/z),n-1)
    return dict(n=n,diff=d.mean(),lo=d.mean()-q*se,hi=d.mean()+q*se,p=p(se),lo_c=d.mean()-q*sc,hi_c=d.mean()+q*sc,p_corr=p(sc),p_w=stats.wilcoxon(d).pvalue)
V=lambda D,a,c:D[D.arm==a].set_index(["rep","fold"]).sort_index()[c]
res={"P1":test(V(df,"A7","map50")-V(df,"A2","map50")),"P2":test(V(df,"A7","rare_ap50")-V(df,"A2","rare_ap50")),"P3":test(V(df,"A2","dece_after")-V(df,"A2","dece_before")),
 "A7_dece":test(V(df,"A7","dece_after")-V(df,"A7","dece_before")),"A2_tta":test(V(df,"A2","tta_map50")-V(df,"A2","map50"))}
# P4, whole window, cluster bootstrap by patient
rows=[]
for a in ("A2","A7"):
    for f in range(5):
        j=f"{a}_r0_f{f}"; d=pd.read_csv(os.path.join(R,"runs",j,"dras.csv"),dtype={"img":str}); q=P[j]; q=q[(q.tp==1)&(q.conf>=.25)]; n=len(d)
        d=d.merge(q[["img","cls","conf","x0","y0","x1","y1","gx0","gy0","gx1","gy1"]],on=["img","cls","conf"],how="left"); assert len(d)==n==len(q) and d.x0.notna().all(),j; d["arm"]=a; rows.append(d)
D=pd.concat(rows)
def iou(A,B):
    w=np.clip(np.minimum(A[:,2],B[:,2])-np.maximum(A[:,0],B[:,0]),0,None)*np.clip(np.minimum(A[:,3],B[:,3])-np.maximum(A[:,1],B[:,1]),0,None); ar=lambda X:(X[:,2]-X[:,0])*(X[:,3]-X[:,1]); return w/(ar(A)+ar(B)-w)
b=D[["x0","y0","x1","y1"]].values; g=D[["gx0","gy0","gx1","gy1"]].values; c=(b[:,:2]+b[:,2:])/2; w=b[:,2:]-b[:,:2]; D["window"]=iou(np.hstack([np.clip(c-w,0,None),c+w]),g)
def p4(A):
    d=A.dras_eigencam-A.dras_random; rng=np.random.default_rng(0); gp=[x.values for _,x in d.groupby(A.img.map(pat))]
    bs=[np.concatenate([gp[i] for i in rng.integers(len(gp),size=len(gp))]).mean() for _ in range(5000)]; lo,hi=np.percentile(bs,[2.5,97.5])
    return dict(n=len(A),images=A.img.nunique(),patients=len(gp),cam=A.dras_eigencam.mean(),rnd=A.dras_random.mean(),window=A.window.mean(),diff=d.mean(),lo=lo,hi=hi,p=stats.wilcoxon(d).pvalue,cam_zero=(A.dras_eigencam<.04).mean())
res["P4"]=p4(D[D.arm=="A2"]); res["P4_A7"]=p4(D[D.arm=="A7"]); D.to_csv(os.path.join(H,"dras_all.csv"),index=False)
# planned secondary: one radiograph per patient (lowest number)
keep={min((u for u in U if pat(u)==k),key=int) for k in {pat(u) for u in U}}; assert len(keep)==213
def ap(c,t,n):
    o=np.argsort(-c,kind="stable"); tp=t[o].cumsum(); r=tp/n; p=tp/np.arange(1,len(o)+1); r=np.r_[0,r,r[-1] if len(r) else 0,1]; p=np.r_[1,p,0,0]; p=np.maximum.accumulate(p[::-1])[::-1]
    x=np.linspace(0,1,101); y=np.interp(x,r,p); return ((y[1:]+y[:-1])/2*np.diff(x)).sum()
out=[]
for j,d in P.items():
    a,r,f=j.split("_"); T=set(fo[r[1:]][f[1:]]["test"]); assert set(d.img)<=T; row=dict(arm=a,rep=int(r[1:]),fold=int(f[1:]))
    for nm,K in (("all",T),("one",T&keep)):
        q=d[d.img.isin(K)]; y=[c for u in K for c in G[u]]; A={c:ap(q[q.cls==c].conf.values,q[q.cls==c].tp.values,y.count(c)) if y.count(c) else np.nan for c in range(6)}
        row.update({"n_"+nm:len(K),"map_"+nm:np.nanmean(list(A.values())),"rare_"+nm:np.nanmean([A[1],A[3]]),"db_"+nm:dece(q.conf.values,q.tp.values),"da_"+nm:dece(q.conf_T.values,q.tp.values)})
    out.append(row)
S=pd.DataFrame(out); S.to_csv(os.path.join(H,"one_per_patient.csv"),index=False); M={}
for nm in ("all","one"):
    for k,(x,y) in {"P1":(("A7","map_"),("A2","map_")),"P2":(("A7","rare_"),("A2","rare_")),"P3":(("A2","da_"),("A2","db_"))}.items():
        x,y=V(S,x[0],x[1]+nm),V(S,y[0],y[1]+nm); M[f"{k}_{nm}"]=dict(first=x.mean(),second=y.mean(),**test(x-y))
res["rescored"]=M; m=S.merge(df,on=["arm","rep","fold"]); print("own AP (conf>=.05) vs run: mAP mean diff %.4f corr %.3f"%((m.map_all-m.map50).mean(),m.map_all.corr(m.map50)))
# operating point
op=[]
for j,d in P.items():
    a,r,f=j.split("_"); x=d[d.conf>=.25]
    for i,nm in enumerate(NEW): op.append((a,r,nm,((x.cls==i)&(x.tp==1)).sum(),((x.cls==i)&(x.tp==0)).sum()))
o=pd.DataFrame(op,columns=["arm","rep","cls","tp","fp"]).groupby(["arm","rep","cls"]).sum().reset_index(); o["sens"]=o.tp/o.cls.map(dict(zip(NEW,NI))); o["ppv"]=o.tp/(o.tp+o.fp); o.to_csv(os.path.join(H,"operating_point_conf025.csv"),index=False)
pc=pd.read_csv(os.path.join(R,"per_class.csv")); pc["cls"]=pc.cls.map(CM); assert pc.cls.notna().all(); pc.to_csv(os.path.join(H,"per_class_corrected.csv"),index=False)
res["counts"]=dict(boxes=NI,radiographs=NR); json.dump(res,open(os.path.join(H,"stats.json"),"w"),indent=1,default=float)
for k,v in {**res,**{"re_"+a:b for a,b in M.items()}}.items():
    if k not in("rescored","counts"): print(k,{a:(round(float(b),4) if a[0]!="p" else float(f"{b:.4g}")) for a,b in v.items()})
print(o[o.arm.isin(["A2","A7"])].round(3).to_string()); print(pc.pivot_table(index="arm",columns="cls",values="ap50",aggfunc=["mean","std"]).round(3).to_string())
print(df.groupby("arm")[["epochs","patience","n_train_orig","n_rfs_extra","n_cp","n_val","n_test","n_dras"]].mean().round(1).to_string()); print("job hours",df.total_seconds.sum()/3600)
print("rare AP per fold\n",df[df.arm.isin(["A2","A7"])].pivot_table(index=["rep","fold"],columns="arm",values=["map50","rare_ap50"]).round(3))
r0=df[df.rep==0].groupby("arm").map50.mean().round(4).to_dict(); print("repeat 1 means",r0)
A=pd.concat([P[j] for j in P if j.startswith("A2_")]); 
for c in("conf","conf_T"): i=np.minimum((A[c]*10).astype(int),9); print(c,A.groupby(i).agg(n=("tp","size"),prec=("tp","mean"),conf=(c,"mean")).round(3).T.to_string())
F={u for u in U if 3 in G[u]}; N_={u for u in U if 1 in G[u]}; print("patients with fracture",len({pat(u) for u in F}),len(F),"infection",len({pat(u) for u in N_}),len(N_)); print("train fractures/fold",[sum(G[u].count(3) for u in fo[r][f]["train"]) for r in fo for f in fo[r]])
# secondary detection: where rare TPs are
for a in("A1","A2","A3","A4","A5","A6","A7"):
    q=pd.concat([P[j].assign(j=j) for j in P if j.startswith(a+"_")]); q=q[(q.conf>=.25)&(q.tp==1)&q.cls.isin([1,3])]; print(a,[(x.j,x.img,NEW[x.cls],round(x.conf,2),"repeat-patient" if x.img in gid else "") for x in q.itertuples()])
