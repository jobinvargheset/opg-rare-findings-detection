"""Which prediction branch made the saved detections? Compare every saved test confidence of one run with both branches (and NMS at IoU 0.7)."""
import sys,os,numpy as np,pandas as pd,cv2,torch,torchvision
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import make_maps as K, net_replica as N
D=K.R+"/runs/A2_r0_f0"; net=N.load(D+"/best.pt"); P=pd.read_csv(D+"/preds_test.csv.gz",dtype={"img":str}); res={True:[],False:[]}; cnt=[]
for u,g in P.groupby("img"):
    im=K.image(u); Hh,W=im.shape[:2]; r=640/max(Hh,W); nw,nh=round(W*r),round(Hh*r); dw,dh=(640-nw)/2,(640-nh)/2
    x=cv2.resize(im,(nw,nh),interpolation=cv2.INTER_LINEAR) if (nw,nh)!=(W,Hh) else im; x=cv2.copyMakeBorder(x,round(dh-.1),round(dh+.1),round(dw-.1),round(dw+.1),cv2.BORDER_CONSTANT,value=(114,)*3); Y=N.forward(net,x)
    for m in (True,False):
        B,S=N.heads(net,Y,m); c=S.argmax(1); s=S.max(1); k=s>=.05
        if m: j=torchvision.ops.nms(torch.tensor(B[k]+c[k][:,None]*7680.).float(),torch.tensor(s[k]).float(),.7).numpy(); cnt.append((len(g),len(j))); B,c,s=B[k][j],c[k][j],s[k][j]
        else: B,c,s=B[k],c[k],s[k]
        B=(B-[round(dw-.1),round(dh-.1)]*2)/r
        for q in g.itertuples():
            z=np.where(c==q.cls)[0]; res[m].append(np.inf if len(z)==0 else min(max(abs(s[i]-q.conf)*100,np.abs(B[i]-[q.x0,q.y0,q.x1,q.y1]).max()) for i in z))
for m in res: e=np.array(res[m]); print("one-to-many + NMS" if m else "one-to-one",f"matched within 1 px and 0.01 confidence: {np.mean(e<1):.3f} of {len(e)}; median {np.median(e):.4f}")
print("detections saved / rebuilt",np.sum(cnt,0))
