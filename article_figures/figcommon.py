import os,sys,json,numpy as np,pandas as pd,matplotlib,cv2; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon,FancyArrowPatch,Rectangle
H=os.path.dirname(os.path.abspath(__file__)); R=H+"/../rerun2_patient_grouped/results"; A=H+"/../rerun2_patient_grouped/analysis"; F=H+"/figures"; FD=H+"/figdata"
O_=H+"/../dataset/unpacked/Dental OPG XRAY Dataset/Dental OPG (Object Detection)/Original Dataset"
B,O,GN,VI,INK,MUT,GR="#2a78d6","#eb6834","#1baf7a","#7d6bd0","#1f1f1e","#5f5e5a","#e4e3df"
CLS=["Caries","Infection","Impacted tooth","Fractured tooth","Broken-down crown/root","Healthy teeth"]; ORD=[5,2,0,4,1,3]; NBOX=[194,37,196,14,97,651]
plt.rcParams.update({"font.family":"Arial","font.size":8.5,"axes.titlesize":9,"axes.edgecolor":"#b5b4ae","axes.labelcolor":INK,"xtick.color":INK,"ytick.color":INK,"axes.spines.top":False,"axes.spines.right":False,"axes.axisbelow":True,"text.color":INK,"pdf.fonttype":42,"legend.frameon":False})
W=174/25.4
def save(f,n): f.savefig(f"{F}/{n}.tiff",dpi=600,pil_kwargs={"compression":"tiff_lzw"}); f.savefig(f"{F}/{n}.pdf",dpi=400); f.savefig(f"{F}/{n}.png",dpi=220); plt.close(f)
def raw(u): return cv2.cvtColor(cv2.imdecode(np.fromfile(f"{O_}/{u}.jpg",np.uint8),1),cv2.COLOR_BGR2GRAY)
def crop(u,x0=0,y0=0,x1=1,y1=1): i=raw(u); h,w=i.shape; return i[int(y0*h):int(y1*h),int(x0*w):int(x1*w)]
def sh(c,k): r=np.array(matplotlib.colors.to_rgb(c)); return tuple(r*k if k<=1 else r+(1-r)*(k-1))
class Board:
    """drawing sheet in millimetres"""
    def __init__(s,h,w=174): s.h,s.w=h,w; s.f=plt.figure(figsize=(w/25.4,h/25.4)); s.a=s.f.add_axes([0,0,1,1]); s.a.set_xlim(0,w); s.a.set_ylim(0,h); s.a.axis("off")
    def poly(s,p,c,ec="white",lw=.6,z=2): s.a.add_patch(Polygon(p,closed=True,fc=c,ec=ec,lw=lw,zorder=z,joinstyle="round"))
    def text(s,x,y,t,fs=8,c=INK,z=9,**k): k={"ha":"center","va":"center","linespacing":1.2,**k}; s.a.text(x,y,t,fontsize=fs,color=c,zorder=z,**k)
    def block(s,x,y,w,h,d,c,t="",fs=8,tc=INK,z=2,b=False):
        e=d*.62; s.poly([(x,y+h),(x+w,y+h),(x+w+d,y+h+e),(x+d,y+h+e)],sh(c,1.4),z=z); s.poly([(x+w,y),(x+w,y+h),(x+w+d,y+h+e),(x+w+d,y+e)],sh(c,.72),z=z); s.poly([(x,y),(x+w,y),(x+w,y+h),(x,y+h)],c,z=z)
        if t: s.text(x+w/2,y+h/2,t,fs,tc,fontweight="bold" if b else None)
    def arrow(s,*p,c="#4a4946",lw=1.2,z=7,ls="-"):
        for q,r in zip(p[:-2],p[1:-1]): s.a.plot([q[0],r[0]],[q[1],r[1]],color=c,lw=lw,zorder=z,ls=ls,solid_capstyle="round")
        s.a.add_patch(FancyArrowPatch(p[-2],p[-1],arrowstyle="-|>",mutation_scale=9,lw=lw,color=c,shrinkA=0,shrinkB=0,zorder=z,ls=ls))
    def img(s,im,x,y,w,h,z=3,frame="#55544f",**k):
        s.a.imshow(im,extent=(x,x+w,y,y+h),zorder=z,aspect="auto",**({"cmap":"gray","vmin":0,"vmax":255} if im.ndim==2 and "cmap" not in k else {}),**k); s.a.set_xlim(0,s.w); s.a.set_ylim(0,s.h)
        if frame: s.a.add_patch(Rectangle((x,y),w,h,fc="none",ec=frame,lw=.8,zorder=z+.1))
    def rect(s,x,y,w,h,c,lw=1.3,ls="-",z=6,fc="none"): s.a.add_patch(Rectangle((x,y),w,h,fc=fc,ec=c,lw=lw,ls=ls,zorder=z))
    def panel(s,x,y,l,t,fs=9): s.text(x,y,l+"  "+t,fs,ha="left",fontweight="bold")
