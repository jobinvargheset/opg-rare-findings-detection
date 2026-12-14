"""Post hoc: repeated radiographs/patients (dup_check.py, confirmed by eye). How many leaked between folds, and do P1-P3 change
when leaked test images (and 178) are dropped from scoring? Models are not retrained. Uses the AP/D-ECE code of img178_sensitivity.py."""
import io,contextlib,os,glob,json,math,numpy as np,pandas as pd
with contextlib.redirect_stdout(io.StringIO()): import img178_sensitivity as S
GROUPS=[[128,65,82],[130,67],[102,86],[70,87],[68,85],[73,94],[134,79],[139,229],[80,97],[71,90],[72,91],[185,44],[109,114],[27,31],[56,8],[21,43]]
g={str(u):i for i,q in enumerate(GROUPS) for u in q}; NM=["Caries","Infection","Impacted","Fractured","Crown/root","Healthy"]
json.dump(GROUPS,open(os.path.join(S.H,"same_patient_groups.json"),"w"))
print("groups",len(GROUPS),"images",len(g),"patients at most",231-len(g)+len(GROUPS))
print("boxes in these images",{NM[c]:sum(S.G[u].count(c) for u in g) for c in range(6)})
for q in GROUPS: print(q,[ "".join(sorted(NM[c][0] if c!=1 else "N" for c in S.G[str(u)])) for u in q])
L={}; out=[]
for r in "01":
    for f in "01234":
        F=S.fo[r][f]; tr={g[u] for u in F["train"] if u in g}; va={g[u] for u in F["val"] if u in g}; L[r,f]={u for u in F["test"] if g.get(u) in tr|va}
        print("rep",r,"fold",f,"test",len(F["test"]),"with same patient in train/val",len(L[r,f]),"| rare boxes there",{NM[c]:sum(S.G[u].count(c) for u in L[r,f]) for c in(1,3)},"of",{NM[c]:sum(S.G.get(u,[]).count(c) for u in F["test"]) for c in(1,3)})
print("leaked test images per repeat",[sum(len(L[r,f]) for f in "01234") for r in "01"])
for p in glob.glob(os.path.join(S.R,"runs","*","preds_test.csv.gz")):
    j=os.path.basename(os.path.dirname(p)); a,r,f=j.split("_"); d=pd.read_csv(p); d["img"]=d.img.astype(str); row=dict(arm=a,rep=int(r[1:]),fold=int(f[1:])); T=S.fo[r[1:]][f[1:]]["test"]; lk=L[r[1:],f[1:]]
    for nm,keep in(("all",set(T)),("clean",set(T)-lk-{"178"})):
        q=d[d.img.isin(keep)]; y=[c for u in keep for c in S.G.get(u,[])]; A={c:S.ap(q[q.cls==c].conf.values,q[q.cls==c].tp.values,y.count(c)) if y.count(c) else np.nan for c in range(6)}
        row.update({"map_"+nm:np.nanmean(list(A.values())),"rare_"+nm:np.nanmean([A[1],A[3]]),"db_"+nm:S.dece(q.conf.values,q.tp.values),"da_"+nm:S.dece(q.conf_T.values,q.tp.values)})
    for nm,keep in(("leaked",lk),("other",set(T)-lk-{"178"})):
        q=d[d.img.isin(keep)&(d.conf>=.25)]; row["tp_"+nm]=q.tp.sum(); row["n_"+nm]=sum(len(S.G.get(u,[])) for u in keep); row["fp_"+nm]=(q.tp==0).sum()
    out.append(row)
D=pd.DataFrame(out); D.to_csv(os.path.join(S.H,"dup_sensitivity.csv"),index=False)
P=lambda a,c:D[D.arm==a].set_index(["rep","fold"]).sort_index()[c]
for nm in("all","clean"): print(nm,"means",{k:round(P(a,k+"_"+nm).mean(),3) for a in("A2",) for k in("map","rare","db","da")},{k+"A7":round(P("A7",k+"_"+nm).mean(),3) for k in("map","rare")},"\n  P1",S.T(P("A7","map_"+nm)-P("A2","map_"+nm)),"\n  P2",S.T(P("A7","rare_"+nm)-P("A2","rare_"+nm)),"\n  P3",S.T(P("A2","da_"+nm)-P("A2","db_"+nm)))
for a in("A2","A7"):
    q=D[D.arm==a].sum(numeric_only=True); print(a,"sensitivity at 0.25: leaked %.3f (%d boxes) other %.3f | PPV leaked %.3f other %.3f"%(q.tp_leaked/q.n_leaked,q.n_leaked,q.tp_other/q.n_other,q.tp_leaked/(q.tp_leaked+q.fp_leaked),q.tp_other/(q.tp_other+q.fp_other)))
