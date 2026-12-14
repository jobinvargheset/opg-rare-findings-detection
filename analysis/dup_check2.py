"""Second pass for separate exposures of one patient: loose matches that agree on one shift and scale (Hough vote), weighted by rarity."""
import os,glob,sys,numpy as np,pandas as pd; from scipy.ndimage import uniform_filter
import dup_check as D
Z=np.load(os.path.join(D.H,"dup_features.npz")); us=[os.path.basename(p)[:-4] for p in sorted(glob.glob(os.path.join(D.O,"*.jpg")))]; n=len(us); K,X=Z["k"][:n],Z["x"][:n]; SC=np.exp(np.linspace(np.log(.75),np.log(1.34),9)); rows=[]
V=X.reshape(-1,128); own=np.repeat(np.arange(n),500)
for a in range(n):
    s=(X[a]@V.T).reshape(500,n,500); s[:,a]=-1; flat=s.reshape(500,-1); cut=np.partition(flat,-60,axis=1)[:,-60]   # each keypoint votes for its 60 nearest over the whole collection
    i,b,j=np.nonzero(s>=cut[:,None,None])
    for q in np.unique(b):
        m=b==q
        if m.sum()<6: continue
        pa,pb=K[a][i[m]],K[q][j[m]]; best=0
        for c in SC:
            t=pb-c*(pa-pa.mean(0))-pa.mean(0)                           # shift in pixels at 640 px width
            ok=(np.abs(t)<170).all(1)
            if ok.sum()<4: continue
            h,_,_=np.histogram2d(t[ok,0],t[ok,1],bins=34,range=[[-170,170]]*2); best=max(best,uniform_filter(h,3,mode="constant").max()*9)
        rows.append((us[a],us[q],int(m.sum()),best))
    if a%40==0: print("done",a,flush=True)
d=pd.DataFrame(rows,columns=["a","b","votes","agree"]); d["pair"]=[tuple(sorted((int(x),int(y)))) for x,y in zip(d.a,d.b)]
r=d.groupby("pair").agg(agree=("agree","sum"),votes=("votes","sum")).sort_values("agree",ascending=False).reset_index(); r["rank"]=np.arange(1,len(r)+1); r.head(1500).to_csv(os.path.join(D.H,"dup_pairs_pass2.csv"),index=False)
print("known separate exposures:",[(p,int(r[r.pair==p]["rank"].iloc[0]),round(r[r.pair==p].agree.iloc[0],1)) for p in((21,43),(27,31),(8,56),(109,114)) if (r.pair==p).any()]); print(r.head(60).to_string(index=False)); print(r.agree.describe(percentiles=[.5,.99,.999]).round(1).to_dict())
