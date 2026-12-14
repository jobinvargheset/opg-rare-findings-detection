"""Recalculates saved results with the equations as printed (numbers as in equations.ORDER)."""
import os,glob,numpy as np,pandas as pd
H=os.path.dirname(os.path.abspath(__file__)); R=H+"/../rerun2_patient_grouped/results"; d=pd.read_csv(R+"/per_run.csv"); ok=lambda n,e,t:print(f"{n:34s} largest difference {e:.2e}","OK" if e<=t else "FAIL")
E=100*d.n_train_orig/(d.n_train_orig+d.n_rfs_extra+d.n_cp); ok("(12) epochs, before rounding",(E-d.epochs).abs().max(),.5)
et,eb,ea=0,0,0
for _,r in d.iterrows():
    f=f"{R}/runs/{r.job}/preds_test.csv.gz"
    if not os.path.exists(f): continue
    p=pd.read_csv(f); pT=1/(1+np.exp(-np.log(p.conf/(1-p.conf))/r.temperature)); et=max(et,(pT-p.conf_T).abs().max())
    def D(c): k=np.minimum((c*10).astype(int),9); return sum(len(g)/len(p)*abs(p.tp[g].mean()-c[g].mean()) for g in p.groupby(k).groups.values())
    eb=max(eb,abs(D(p.conf)-r.dece_before)); ea=max(ea,abs(D(p.conf_T)-r.dece_after))
ok("(15) temperature scaling",et,1e-3); ok("(16) D-ECE before",eb,1e-3); ok("(16) D-ECE after",ea,1e-3)
P=pd.read_csv(R+"/primary_tests.csv"); pc=[c for c in P.columns if c.startswith("p_") and c!="p_holm"]; print(P[["id","p_holm"]+pc].to_string()); 
raw=np.where(P.id=="P4",P.get("p_wilcoxon",P.get("p_w")),P.p_t); o=np.argsort(raw); q=raw[o]; a=[min(1,max((5-j)*q[j-1] for j in range(1,i+1))) for i in range(1,5)]; ok("(19) Holm",np.abs(np.array(a)-P.p_holm.values[o]).max(),1e-6)
from scipy import stats; import json; S=json.load(open(R+"/../analysis/stats.json"))
for k,c in (("P1","map50"),("P2","rare_ap50")):
    x=d[d.arm.isin(["A2","A7"])].pivot_table(index=["rep","fold"],columns="arm",values=c); v=(x.A7-x.A2).values; t=v.mean()/(v.std(ddof=1)*np.sqrt(1/10+1/4)); ok(f"(20) corrected test, {k}",abs(2*stats.t.sf(abs(t),9)-S[k]["p_corr"]),1e-6)
