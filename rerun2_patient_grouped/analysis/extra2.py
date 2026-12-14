import glob,os,json,numpy as np,pandas as pd
from PIL import Image,ImageOps
H=os.path.dirname(os.path.abspath(__file__)); O=os.path.join(H,"..","..","dataset","unpacked","Dental OPG XRAY Dataset","Dental OPG (Object Detection)","Original Dataset"); s={0:[],2:[]}
for p in glob.glob(O+"/*.txt"):
    j=p[:-4]+".jpg"
    if not os.path.exists(j) : continue
    W,h=ImageOps.exif_transpose(Image.open(j)).size; k=min(1,1280/max(W,h))
    for l in open(p):
        if l.strip():
            c,_,_,w,q=[float(v) for v in l.split()[:5]]
            if int(c) in s: s[int(c)].append(k*(w*W*q*h)**.5)
print("median sqrt area px (max side 1280): caries",np.median(s[0]),len(s[0]),"impacted",np.median(s[2]),len(s[2]))
R1=os.path.join(H,"..","..","results","results"); R2=os.path.join(H,"..","results")
for nm,R in(("rerun1",R1),("rerun2",R2)):
    t={}
    for p in glob.glob(R+"/runs/*/preds_test.csv.gz"):
        a=os.path.basename(os.path.dirname(p))[:2]; d=pd.read_csv(p); d=d[(d.conf>=.25)&d.cls.isin([1,3])]; x=t.setdefault(a,[0,0,0,0]); x[0]+=((d.cls==3)&(d.tp==1)).sum(); x[1]+=((d.cls==1)&(d.tp==1)).sum(); x[2]+=((d.cls==3)&(d.tp==0)).sum(); x[3]+=((d.cls==1)&(d.tp==0)).sum()
    print(nm,"fracTP infTP fracFP infFP",{k:[int(v) for v in x] for k,x in sorted(t.items())})
