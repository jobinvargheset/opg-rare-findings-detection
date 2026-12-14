"""Rebuild the repeat factors and the copy-paste images of one training fold with the study's own functions (seed of run A7_r0_f0)."""
import sys,os,json,numpy as np,pandas as pd,cv2
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import make_maps as K; X=K.X; R=K.R
fo=json.load(open(R+"/folds.json")); m=json.load(open(R+"/dataset_meta.json")); tr=fo["0"]["0"]["train"]; W=X.WORK+"/cp"; [os.makedirs(W+"/"+d,exist_ok=True) for d in ("images","labels","src")]
L={u:X.read_label(f"{K.O}/{u}.txt") for u in m["files"]}
for u in tr: 
    if not os.path.exists(f"{W}/src/{u}.png"): cv2.imwrite(f"{W}/src/{u}.png",K.image(u))
X.img_path=lambda u:f"{W}/src/{u}.png"; rng=np.random.default_rng(0); k=X.rfs_copies(tr,L,rng); n=X.copy_paste(tr,L,m["rare"],rng,W); r=pd.read_csv(R+"/per_run.csv").set_index("job").loc["A7_r0_f0"]
print("repeats",sum(k.values()),"recorded",r.n_rfs_extra,"| synthetic",n,"recorded",r.n_cp)
