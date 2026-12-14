"""First run, all arms: correct rare-class detections (conf >= 0.25) by whether the patient was also in train/val of that fold."""
import glob,json,os,pandas as pd
H=os.path.dirname(os.path.abspath(__file__)); R=os.path.join(H,"..","..","results","results"); g={str(u):i for i,q in enumerate(json.load(open(os.path.join(H,"..","..","analysis","same_patient_groups.json")))) for u in q}; fo=json.load(open(os.path.join(R,"folds.json"))); o=[]
for p in glob.glob(R+"/runs/*/preds_test.csv.gz"):
    a,r,f=os.path.basename(os.path.dirname(p)).split("_"); F=fo[r[1:]][f[1:]]; s={g[str(u)] for k in("train","val") for u in F[k] if str(u) in g}; d=pd.read_csv(p,dtype={"img":str}); d=d[(d.conf>=.25)&(d.tp==1)&d.cls.isin([1,3])]; o+=[(a,g.get(u) in s) for u in d.img]
d=pd.DataFrame(o,columns=["arm","seen"]); print(d.groupby("arm").seen.agg(["sum","size"])); print("all",d.seen.sum(),"of",len(d))
