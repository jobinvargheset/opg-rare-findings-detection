"""Post hoc detail: rare true positives on leaked images, train-only exposure, per-class AP, P4 and corrected tests without repeated patients."""
import io,contextlib,os,glob,json,math,numpy as np,pandas as pd
from scipy import stats
with contextlib.redirect_stdout(io.StringIO()): import dup_sensitivity as D
S=D.S; g=D.g; NM=D.NM
for r in "01":
    c=[0,0]
    for f in "01234":
        F=S.fo[r][f]; tr={g[u] for u in F["train"] if u in g}; va={g[u] for u in F["val"] if u in g}
        c[0]+=sum(g.get(u) in tr for u in F["test"] if u in g); c[1]+=sum(g.get(u) in va and g.get(u) not in tr for u in F["test"] if u in g)
    print("repeat",r,"test images with same patient in training",c[0],"| only in inner validation",c[1])
print("train/val pairs split inside a fold:",[len({g[u] for u in S.fo[r][f]["train"] if u in g}&{g[u] for u in S.fo[r][f]["val"] if u in g}) for r in "01" for f in "01234"])
rows=[]
for p in glob.glob(os.path.join(S.R,"runs","A[27]_*","preds_test.csv.gz")):
    a,r,f=os.path.basename(os.path.dirname(p)).split("_"); d=pd.read_csv(p); d["img"]=d.img.astype(str); L=D.L[r[1:],f[1:]]; d["lk"]=d.img.isin(L); T=S.fo[r[1:]][f[1:]]["test"]
    q=d[d.conf>=.25]
    for c in range(6):
        for lk in(True,False):
            x=q[(q.cls==c)&(q.lk==lk)]; n=sum(S.G.get(u,[]).count(c) for u in T if (u in L)==lk); keep=[u for u in T if (u in L)==lk]; y=d[(d.cls==c)&(d.lk==lk)]
            rows.append(dict(arm=a,rep=r,fold=f,cls=NM[c],leaked=lk,tp=int(x.tp.sum()),fp=int((x.tp==0).sum()),n=n,ap=S.ap(y.conf.values,y.tp.values,n) if n else np.nan))
R=pd.DataFrame(rows); R.to_csv(os.path.join(S.H,"dup_detail.csv"),index=False)
print(R.groupby(["cls","arm","rep","leaked"])[["tp","fp","n"]].sum().unstack("leaked").to_string())
print("AP not leaked\n",R[~R.leaked].groupby(["cls","arm"]).ap.agg(["mean","count"]).round(3))
# corrected (Nadeau-Bengio) for the clean subset
ra=185.; 
E=D.D
for nm,a,b,c1,c2 in(("P1","A7","A2","map_clean","map_clean"),("P2","A7","A2","rare_clean","rare_clean"),("P3","A2","A2","da_clean","db_clean")):
    x=(D.P(a,c1)-D.P(b,c2)).values; n=len(x); se=math.sqrt((1/n+46/157)*x.var(ddof=1)); q=stats.t.ppf(.975,n-1); print(nm,"NB %.4f (%.4f to %.4f) p=%.2f"%(x.mean(),x.mean()-q*se,x.mean()+q*se,2*stats.t.sf(abs(x.mean()/se),n-1)))
print(D.P("A2","rare_clean").round(3).to_dict(),D.P("A7","rare_clean").round(3).to_dict())
h=[p for p in glob.glob(os.path.join(S.R,"runs","A2_r0_*","*dras*"))]; print(h[:1])
if h:
    z=[]
    for p in h: x=pd.read_csv(p); x["img"]=x.img.astype(str); f=os.path.basename(os.path.dirname(p)).split("_")[2][1:]; x["lk"]=x.img.isin(D.L["0",f]); z.append(x)
    z=pd.concat(z); 
    for nm,x in(("all",z),("clean",z[~z.lk&(z.img!="178")])):
        v=(x.dras_eigencam-x.dras_random); rng=np.random.default_rng(0); G=[w.values for _,w in v.groupby(x.img)]; B=[np.concatenate([G[i] for i in rng.integers(0,len(G),len(G))]).mean() for _ in range(5000)]
        print("P4",nm,len(x),x.img.nunique(),"%.3f %.3f diff %.3f (%.3f to %.3f)"%(x.dras_eigencam.mean(),x.dras_random.mean(),v.mean(),*np.percentile(B,[2.5,97.5])),"p",stats.wilcoxon(x.dras_eigencam,x.dras_random).pvalue)
