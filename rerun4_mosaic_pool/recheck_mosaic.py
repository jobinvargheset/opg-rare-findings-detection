"""Independent recalculation of the mosaic result: own matching of the raw detections to the supplied label files (not the tp column, not mosaic_pool.py).
Images wider than 1280 px were shrunk to 1280 before prediction, so box positions are scaled the same way."""
import os,glob,csv,gzip,json,itertools,collections,numpy as np
from PIL import Image,ImageOps
H=os.path.dirname(os.path.abspath(__file__)); R=H+"/results/results"; O=glob.glob(H+"/../dataset/unpacked/*/Dental OPG (Object Detection)/Original Dataset")[0]
T="20 53 55 76 77 79 84 104 106 127 143 146 150 157 160 166 202 208 209 217 227 228 241".split(); G={}
for u in T:
    W,h=ImageOps.exif_transpose(Image.open(f"{O}/{u}.jpg")).size; z=min(1,1280/max(W,h)); W,h=round(W*z),round(h*z); G[u]=[(int(float(q[0])),(float(q[1])-float(q[3])/2)*W,(float(q[2])-float(q[4])/2)*h,(float(q[1])+float(q[3])/2)*W,(float(q[2])+float(q[4])/2)*h) for q in (l.split() for l in open(f"{O}/{u}.txt")) if q]
def iou(a,b): i=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1])); return i/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-i)
def found(job,conf=.25):
    P=collections.defaultdict(list)
    for r in csv.DictReader(gzip.open(f"{R}/runs/{job}/preds_best.csv.gz","rt")):
        if float(r["conf"])>=conf: P[r["img"]].append((float(r["conf"]),int(float(r["cls"])),[float(r[k]) for k in ("x0","y0","x1","y1")]))
    o={}; fp=0
    for u in T:
        hit=set()
        for c,k,b in sorted(P[u],key=lambda q:-q[0]):
            z=[(iou(b,g[1:]),j) for j,g in enumerate(G[u]) if g[0]==k and j not in hit]; best=max(z,default=(0,0)); (hit.add(best[1]) if best[0]>=.5 else None); fp+=best[0]<.5
        o[u]=hit
    return o,fp/len(T)
F={(c,m,b):found(f"{c}_{m}_b{b}") for c in ("ALL","TRAIN") for m in ("y26s","y5m") for b in range(3)}; D={}; n=collections.Counter()
for u in T:
    f=[j for j,g in enumerate(G[u]) if g[0]!=5]
    if not f: continue
    s={k:len(v[0][u]&set(f))/len(f) for k,v in F.items()}; D[u]=np.mean([s["ALL",m,b]-s["TRAIN",m,b] for m in ("y26s","y5m") for b in range(3)]); [n.update({k[0]:len(v[0][u]&set(f))}) for k,v in F.items()]
d=np.array(list(D.values())); S=np.array(list(itertools.product((1,-1),repeat=len(d))),np.int8); p=(np.abs(S@d/len(d))>=abs(d.mean())-1e-12).mean(); r=np.random.default_rng(1); ci=np.percentile(d[r.integers(0,len(d),(20000,len(d)))].mean(1),[2.5,97.5])
q=json.load(open(R+"/mosaic_results.json"))["best_conf0.25"]["findings"]; print("images",len(d),"difference",round(d.mean(),4),"CI",ci.round(3),"exact p",p,"boxes",dict(n),"| run said",round(q["mean_diff"],4),q["p_sign_flip"],q["boxes_found"]); print("false detections per image",{c:round(np.mean([v[1] for k,v in F.items() if k[0]==c]),2) for c in ("ALL","TRAIN")}); print("images with rise/none/fall",(d>1e-9).sum(),(abs(d)<1e-9).sum(),(d<-1e-9).sum())
json.dump(dict(diff=float(d.mean()),p=float(p),images={k:float(v) for k,v in D.items()},fp={c:float(np.mean([v[1] for k,v in F.items() if k[0]==c])) for c in ("ALL","TRAIN")}),open(H+"/results/recheck.json","w"),indent=1)
