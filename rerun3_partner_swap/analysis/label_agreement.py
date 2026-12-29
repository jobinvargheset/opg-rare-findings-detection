"""Label agreement between copies of one radiograph (post hoc, descriptive): register copy A to copy B with SIFT + affine RANSAC,
map A's boxes, match boxes one to one by best IoU (any class), then compare classes. Boxes outside the shared view are left out."""
import os,json,itertools,warnings; warnings.filterwarnings("ignore")
import numpy as np; from PIL import Image,ImageOps
from skimage.feature import SIFT,match_descriptors; from skimage.measure import ransac; from skimage.transform import AffineTransform; from skimage.exposure import equalize_adapthist
from scipy.optimize import linear_sum_assignment
H=os.path.dirname(os.path.abspath(__file__)); O=os.path.join(H,"..","..","dataset","unpacked","Dental OPG XRAY Dataset","Dental OPG (Object Detection)","Original Dataset")
G=[("65","82"),("65","128"),("82","128"),("67","130"),("86","102"),("70","87"),("68","85"),("73","94"),("79","134"),("139","229"),("80","97"),("71","90"),("72","91"),("44","185")]
NM=["caries","infection","impacted","fractured","crown/root","healthy"]
def load(u):
    g=ImageOps.exif_transpose(Image.open(f"{O}/{u}.jpg")).convert("L"); s=800/max(g.size); g=g.resize((round(g.width*s),round(g.height*s)),Image.LANCZOS)
    b=[]
    for l in open(f"{O}/{u}.txt"):
        if l.strip(): c,x,y,w,h=[float(v) for v in l.split()[:5]]; b.append((int(c),(x-w/2)*g.width,(y-h/2)*g.height,(x+w/2)*g.width,(y+h/2)*g.height))
    return np.asarray(g)/255.,b
def feat(g):
    d=SIFT(upsampling=1); d.detect_and_extract(equalize_adapthist(g,clip_limit=.01)); return d.keypoints[:,::-1],d.descriptors
C={u:load(u) for u in sorted({u for p in G for u in p})}; F={u:feat(v[0]) for u,v in C.items()}; Fm={}
def reg(a,b):
    best=(0,None,False)
    for m in (False,True):
        if m: k,d=feat(C[a][0][:,::-1])
        else: k,d=F[a]
        q=match_descriptors(d,F[b][1],max_ratio=.8,cross_check=True)
        if len(q)<6: continue
        t,i=ransac((k[q[:,0]],F[b][0][q[:,1]]),AffineTransform,min_samples=3,residual_threshold=5,max_trials=3000,rng=0)
        if i is not None and i.sum()>best[0]: best=(int(i.sum()),t,m)
    return best
def iou(p,q): x=max(0,min(p[2],q[2])-max(p[0],q[0]))*max(0,min(p[3],q[3])-max(p[1],q[1])); return x/((p[2]-p[0])*(p[3]-p[1])+(q[2]-q[0])*(q[3]-q[1])-x)
out=[]
for a,b in G:
    n,t,m=reg(a,b); ga,gb=C[a][0],C[b][0]; A=[]
    for c,x0,y0,x1,y1 in C[a][1]:
        if m: x0,x1=ga.shape[1]-x1,ga.shape[1]-x0
        z=t(np.array([[x0,y0],[x1,y0],[x1,y1],[x0,y1]])); A.append((c,*z.min(0),*z.max(0)))
    inb=lambda r,g:0<=(r[1]+r[3])/2<g.shape[1] and 0<=(r[2]+r[4])/2<g.shape[0]
    ti=t.inverse; B_=C[b][1]
    def ina(r): q=ti(np.array([[(r[1]+r[3])/2,(r[2]+r[4])/2]]))[0]; return 0<=q[0]<ga.shape[1] and 0<=q[1]<ga.shape[0]
    a_out=[r[0] for r in A if not inb(r,gb)]; b_out=[r[0] for r in B_ if not ina(r)]; A=[r for r in A if inb(r,gb)]; B1=[r for r in B_ if ina(r)]
    M=np.array([[iou(p[1:],q[1:]) for q in B1] for p in A]).reshape(len(A),len(B1)); r,c=linear_sum_assignment(-M); P=[(i,j,M[i,j]) for i,j in zip(r,c) if M[i,j]>=.3]
    ua=[A[i][0] for i in range(len(A)) if i not in {p[0] for p in P}]; ub=[B1[j][0] for j in range(len(B1)) if j not in {p[1] for p in P}]
    out.append(dict(a=a,b=b,inliers=n,mirrored=m,scale=[round(float(v),3) for v in t.scale],same=[NM[A[i][0]] for i,j,_ in P if A[i][0]==B1[j][0]],diff=[(NM[A[i][0]],NM[B1[j][0]]) for i,j,_ in P if A[i][0]!=B1[j][0]],only_a=[NM[k] for k in ua],only_b=[NM[k] for k in ub],outside=[[NM[k] for k in a_out],[NM[k] for k in b_out]],ious=[round(float(v),2) for *_,v in P]))
    print(a,b,"inliers",n,"mirror",m,"| same",out[-1]["same"],"| class differs",out[-1]["diff"],"| only",a,out[-1]["only_a"],"| only",b,out[-1]["only_b"],"| outside",a_out,b_out,"| IoU",out[-1]["ious"])
json.dump(out,open(os.path.join(H,"label_agreement.json"),"w"),indent=1)
for name,sel in(("all 14 pairs",out),("one pair per group (12)",[o for o in out if (o["a"],o["b"]) not in(("65","82"),("82","128"))])):
    s=sum(len(o["same"]) for o in sel); d=sum(len(o["diff"]) for o in sel); u=sum(len(o["only_a"])+len(o["only_b"]) for o in sel); f=lambda o,k:sum(x!="healthy" for x in o[k])
    fs=sum(f(o,"same") for o in sel); fd=sum(1 for o in sel for x in o["diff"]); fu=sum(f(o,"only_a")+f(o,"only_b") for o in sel); full=sum(not(o["diff"] or o["only_a"] or o["only_b"]) for o in sel)
    print(name,"| boxes matched, same class",s,"| matched, class differs",d,"| in one copy only",u,"| share agreed",round(s/(s+d+u),3),"| findings without healthy: same",fs,"differ",fd,"one copy only",fu,"| pairs in full agreement",full,"of",len(sel))
