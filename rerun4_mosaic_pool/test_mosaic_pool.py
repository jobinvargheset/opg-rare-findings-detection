"""Local checks without training: builds, labels, pairing, and recovery of a planted effect."""
import sys,types; m=types.ModuleType("ultralytics"); m.YOLO=lambda *a,**k:None; sys.modules["ultralytics"]=m
import os,cv2,numpy as np,pandas as pd,mosaic_pool as Q,xcd_base as B
Q.prepare(); O,W=Q.OUT,Q.WORK; bs=B.jload(O+"/build_summary.json"); labels={u:B.read_label(B.lbl_path(u)) for u in B.jload(O+"/dataset_meta.json")["files"]}
assert "".join(B.jload(O+"/plan_b0.json")[0]["ALL"])  # plan readable
a=B.jload(O+"/plan_b0.json"); import pathlib
same=np.mean([np.array_equal(cv2.imread(f"{W}/ALL_b0/images/{q['name']}.jpg"),cv2.imread(f"{W}/TRAIN_b0/images/{q['name']}.jpg")) for q in a]); noheld=np.mean([q["ALL"]==q["TRAIN"] for q in a]); print("mosaics identical in both conditions",round(same,3),"expected",round(noheld,3)); assert same==noheld
print("copied boxes per build",[bs[f"ALL_b{b}"]["n_copied"] for b in range(3)],"boxes",sum(len(labels[u]) for u in Q.TEST),"findings images",sum((labels[u][:,0]!=5).any() for u in Q.TEST))
sh=[]
for q in a[:6]:
    r=[]
    for c in ("ALL","TRAIN"):
        im=cv2.imread(f"{W}/{c}_b0/images/{q['name']}.jpg"); H=im.shape[0]
        for k,x,y,w,h in B.read_label(f"{W}/{c}_b0/labels/{q['name']}.txt"): cv2.rectangle(im,(int((x-w/2)*640),int((y-h/2)*H)),(int((x+w/2)*640),int((y+h/2)*H)),[(0,0,255),(255,0,255),(255,255,0),(0,255,255),(0,165,255),(0,255,0)][int(k)],2)
        cv2.putText(im,c+" "+",".join(q[c]),(5,18),0,.55,(0,255,255),2); r.append(cv2.resize(im,(640,340)))
    sh.append(np.hstack(r))
cv2.imwrite(O+"/sheet.png",np.vstack(sh))
def fake(eff,seed):
    g=np.random.default_rng(seed)
    for j in Q.job_list():
        c,mk,b=j.split("_"); rd=f"{O}/runs/{j}"; os.makedirs(rd,exist_ok=True); rows=[]
        for u in Q.TEST:
            H,W0=cv2.imread(B.img_path(u)).shape[:2]
            for k,x,y,w,h in labels[u]:
                if g.random()<.35+(eff if c=="ALL" else 0): z=B.xywhn_to_xyxy((k,x,y,w,h),W0,H); rows.append(dict(img=u,cls=int(k),conf=.6,tp=1,iou=1,x0=z[0],y0=z[1],x1=z[2],y1=z[3],gx0=z[0],gy0=z[1],gx1=z[2],gy1=z[3]))
        for w in ("best","last"): pd.DataFrame(rows).to_csv(f"{rd}/preds_{w}.csv.gz",index=False)
        B.jsave({"job":j},rd+"/metrics.json")
    Q.analyse(); r=B.jload(O+"/mosaic_results.json"); f=r["best_conf0.25"]["findings"]; return f["mean_diff"],f["p_sign_flip"],f["n_images"],f["boxes_found"]
import io,contextlib
for e in (0,.3):
    with contextlib.redirect_stdout(io.StringIO()): v=[fake(e,s) for s in range(4)]
    print("planted",e,"recovered",[(round(x[0],3),round(x[1],4)) for x in v],v[0][2:])
