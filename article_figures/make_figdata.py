"""Numbers behind the new figures, all from the saved outputs of the second run (plus the saved detections of the first run).
Run:  python make_figdata.py <empty work folder>   (needs OpenCV). Writes figdata/*.csv"""
import os,sys,json,glob,math,numpy as np,pandas as pd,cv2
H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,H); import make_maps as K; X=K.X; R=K.R; FD=H+"/figdata"
m=json.load(open(R+"/dataset_meta.json")); fo=json.load(open(R+"/folds.json")); L={u:X.read_label(f"{K.O}/{u}.txt") for u in m["files"]}; run=pd.read_csv(R+"/per_run.csv").set_index("job")
def boxes(u,W,Hh): r=L[u]; return np.c_[(r[:,1]-r[:,3]/2)*W,(r[:,2]-r[:,4]/2)*Hh,(r[:,1]+r[:,3]/2)*W,(r[:,2]+r[:,4]/2)*Hh]
def iou(a,B):
    w=np.clip(np.minimum(a[2],B[:,2])-np.maximum(a[0],B[:,0]),0,None)*np.clip(np.minimum(a[3],B[:,3])-np.maximum(a[1],B[:,1]),0,None); return w/((a[2]-a[0])*(a[3]-a[1])+(B[:,2]-B[:,0])*(B[:,3]-B[:,1])-w)
# 1 boxes shown to the network per epoch, baseline and combined arm (data sets rebuilt with the study's own functions and seeds)
W0=X.WORK+"/all"; os.makedirs(W0+"/src",exist_ok=True); SZ={}
for u in m["files"]:
    p=f"{W0}/src/{u}.png"; im=cv2.imread(p) if os.path.exists(p) else K.image(u); SZ[u]=im.shape[:2]
    if not os.path.exists(p): cv2.imwrite(p,im)
X.img_path=lambda u:f"{W0}/src/{u}.png"; cnt=lambda us: np.bincount(np.concatenate([L[u][:,0] for u in us]).astype(int),minlength=6)
o=[]; fr=[]
for r in fo:
    for f in fo[r]:
        tr=fo[r][f]["train"]; j=f"A7_r{r}_f{f}"; d=f"{W0}/{j}"; [os.makedirs(d+"/"+q,exist_ok=True) for q in ("images","labels")]
        rng=np.random.default_rng(int(run.loc[j,"seed"])); k=X.rfs_copies(tr,L,rng); n=X.copy_paste(tr,L,m["rare"],rng,d); assert sum(k.values())==run.loc[j,"n_rfs_extra"] and n==run.loc[j,"n_cp"],(j,sum(k.values()),n)
        base=cnt(tr); rfs=sum(k[u]*np.bincount(L[u][:,0].astype(int),minlength=6) for u in tr); cp=np.zeros(6,int); cpn=np.zeros(6,int)
        for p in glob.glob(d+"/labels/*.txt"): y=np.bincount(np.loadtxt(p,ndmin=2)[:,0].astype(int),minlength=6); cp+=y; cpn+=y-np.bincount(L[os.path.basename(p)[:-8]][:,0].astype(int),minlength=6)
        f_=[sum((L[u][:,0]==c).any() for u in tr)/len(tr) for c in range(6)]
        for c in range(6): o.append((r,f,c,base[c],base[c]+rfs[c]+cp[c],cpn[c],f_[c],max(1,math.sqrt(.5/f_[c]))))
pd.DataFrame(o,columns=["rep","fold","cls","distinct","shown","pasted","freq","factor"]).to_csv(FD+"/shown.csv",index=False); print("copy-paste and RFS counts reproduced in 10 of 10 runs")
# 2 sensitivity surface, PR points and confusion, pooled over folds
P={j:pd.read_csv(f"{R}/runs/{j}/preds_test.csv.gz",dtype={"img":str}) for j in run.index if run.loc[j,"arm"] in("A2","A7")}
def match(d,c,t):
    """greedy matching by confidence at IoU t; returns confidences and TP flags"""
    d=d[d.cls==c].sort_values("conf",ascending=False,kind="stable"); used={}; z=[]
    for q in d.itertuples():
        G=boxes(q.img,SZ[q.img][1],SZ[q.img][0])[L[q.img][:,0]==c]; us=used.setdefault(q.img,set()); v=iou([q.x0,q.y0,q.x1,q.y1],G) if len(G) else np.zeros(0); v=np.array([-1 if i in us else a for i,a in enumerate(v)])
        ok=len(v)>0 and v.max()>=t; z.append(ok)
        if ok: us.add(int(v.argmax()))
    return d.conf.values,np.array(z,bool)
NB=cnt(m["files"]); T=np.arange(.3,.901,.05); C=np.arange(.05,.9001,.025); S=[]; PR=[]
for a in ("A2","A7"):
    for c in range(6):
        for t in T:
            M=[match(P[j],c,t-1e-9) for j in P if j.startswith(a)]; cf=np.concatenate([x[0] for x in M]); tp=np.concatenate([x[1] for x in M])
            for q in C: S.append((a,c,round(t,2),round(q,3),tp[cf>=q].sum()/(2*NB[c]),(cf>=q).sum()))
            if abs(t-.5)<1e-6:
                i=np.argsort(-cf,kind="stable"); y=tp[i].cumsum(); PR.append(pd.DataFrame(dict(arm=a,cls=c,conf=cf[i],rec=y/(2*NB[c]),prec=y/np.arange(1,len(y)+1))))
S=pd.DataFrame(S,columns=["arm","cls","iou","conf","sens","n"]); S.to_csv(FD+"/surface.csv",index=False); pd.concat(PR).to_csv(FD+"/pr.csv",index=False)
z=S[(S.conf==.25)&(S.iou==.5)]; op=pd.read_csv(H+"/../rerun2_patient_grouped/analysis/operating_point_conf025.csv"); NEW={"Caries":0,"Infection":1,"Impacted tooth":2,"Fractured tooth":3,"Broken-down crown/root":4,"Healthy teeth":5}
for q in z.itertuples(): e=op[(op.arm==q.arm)&(op.cls.map(NEW)==q.cls)].tp.sum()/(2*NB[q.cls]); print(q.arm,q.cls,round(q.sens,4),round(e,4),"OK" if abs(e-q.sens)<1e-9 else "DIFF")
# confusion at conf>=0.25, IoU>=0.5: boxes matched without regard to class, one to one, best confidence first
o=np.zeros((2,7,7),int)
for ai,a in enumerate(("A2","A7")):
    for j in P:
        if not j.startswith(a): continue
        r,f=j.split("_")[1][1:],j.split("_")[2][1:]; d=P[j][P[j].conf>=.25].sort_values("conf",ascending=False,kind="stable")
        for u in fo[r][f]["test"]:
            G=boxes(u,SZ[u][1],SZ[u][0]); g=L[u][:,0].astype(int); us=set()
            for q in d[d.img==u].itertuples():
                v=iou([q.x0,q.y0,q.x1,q.y1],G) if len(G) else np.zeros(0); v=np.array([-1 if i in us else a_+(1 if g[i]==q.cls and a_>=.5 else 0) for i,a_ in enumerate(v)])
                if len(v) and v.max()>=.5: i=int(v.argmax()); us.add(i); o[ai,g[i],q.cls]+=1
                else: o[ai,6,q.cls]+=1
            for i in range(len(g)):
                if i not in us: o[ai,g[i],6]+=1
np.save(FD+"/confusion.npy",o); print(o)
# 3 first run: rare findings found, seen or unseen patient; second run the same (no patient is ever seen)
g=pd.read_csv(H+"/../analysis/dup_detail.csv"); g=g[g.cls.isin(["Infection","Fractured"])]; print(g.groupby(["arm","leaked"])[["tp","n"]].sum())
