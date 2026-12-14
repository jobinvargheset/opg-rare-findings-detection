"""Figures that need the dataset images: fig2 (crops) and fig8 (full radiographs)."""
import os,glob,json,numpy as np,pandas as pd,matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image,ImageOps
H=os.path.dirname(os.path.abspath(__file__)); R=os.path.join(H,"..","rerun2_patient_grouped","results"); F=os.path.join(H,"figures")
O=os.path.join(H,"..","dataset","unpacked","Dental OPG XRAY Dataset","Dental OPG (Object Detection)","Original Dataset")
B,OR,INK="#2a78d6","#eb6834","#1f1f1e"; plt.rcParams.update({"font.family":"Arial","font.size":9,"text.color":INK,"pdf.fonttype":42})
NEW=["Caries","Infection","Impacted tooth","Fractured tooth","Broken-down crown/root","Healthy teeth"]; CODE=["C","I","M","F","B","H"]
ORDER=[5,2,0,4,1,3]; N={0:(194,117),1:(37,23),2:(196,86),3:(14,13),4:(97,50),5:(651,221)}
U=[os.path.basename(p)[:-4] for p in sorted(glob.glob(os.path.join(O,"*.jpg")))]
L={u:(np.array([[float(v) for v in l.split()[:5]] for l in open(os.path.join(O,u+".txt")) if l.strip()]).reshape(-1,5) if os.path.exists(os.path.join(O,u+".txt")) else np.zeros((0,5))) for u in U}
img=lambda u:ImageOps.exif_transpose(Image.open(os.path.join(O,u+".jpg"))).convert("L")
def save(f,n): f.savefig(f"{F}/{n}.tiff",dpi=600,pil_kwargs={"compression":"tiff_lzw"}); f.savefig(f"{F}/{n}.pdf",dpi=400); f.savefig(f"{F}/{n}.png",dpi=200); plt.close(f)
# fig1: random boxes, one per radiograph
rng=np.random.default_rng(0); f,ax=plt.subplots(6,6,figsize=(6.9,8.3)); res=[]; TT=[]
for k,c in enumerate(ORDER):
    us=[u for u in U if (L[u][:,0]==c).any()]; pk=[us[i] for i in rng.permutation(len(us))[:6]]
    for j,u in enumerate(pk):
        r=L[u][L[u][:,0]==c]; r=r[rng.integers(len(r))]; im=img(u); W,Hh=im.size
        x0,y0,x1,y1=[int(v) for v in (max(0,(r[1]-r[3])*W),max(0,(r[2]-r[4])*Hh),min(W,(r[1]+r[3])*W),min(Hh,(r[2]+r[4])*Hh))]
        a=ax[k,j]; a.imshow(np.asarray(im)[y0:y1,x0:x1],cmap="gray",vmin=0,vmax=255,interpolation="lanczos"); a.axis("off"); res.append(y1-y0)
    TT.append((k,f"{'ABCDEF'[k]}  {NEW[c]} ({N[c][0]} boxes in {N[c][1]} radiographs)")); print(NEW[c],pk)
f.subplots_adjust(left=.01,right=.99,top=.965,bottom=.005,hspace=.24,wspace=.05)
for k,t in TT: f.text(.012,ax[k,0].get_subplotspec().get_position(f).y1+.006,t,fontsize=9,va="bottom")
save(f,"fig2"); print("crop heights px",min(res),int(np.median(res)),max(res))
# full radiographs: for each rare class, the radiograph with most distinct classes (tie: most boxes of the rare class, then lowest number)
sel=[]
for c in (3,1):
    us=[u for u in U if (L[u][:,0]==c).any() and u not in sel]; sel.append(min(us,key=lambda u:(-len(set(L[u][:,0])),-(L[u][:,0]==c).sum(),int(u))))
print("selected",sel,[sorted(CODE[int(i)] for i in L[u][:,0]) for u in sel]); fo=json.load(open(f"{R}/folds.json"))
f,ax=plt.subplots(3,2,figsize=(6.9,6.0))
def box(a,x0,y0,x1,y1,c,col,ls="-"):
    a.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,fill=False,ec=col,lw=1.3,ls=ls)); a.text(x0+2,y0-4,CODE[int(c)],fontsize=7.5,color="white",va="bottom",bbox=dict(fc=col,ec="none",pad=.8))
for j,u in enumerate(sel):
    im=img(u); s=min(1,1280/max(im.size)); im=im.resize((round(im.width*s),round(im.height*s)),Image.LANCZOS); W,Hh=im.size; fd=[k for k,v in fo["0"].items() if u in v["test"]][0]
    for i,t in enumerate(("Reference","Baseline","RFS + CP")):
        a=ax[i,j]; a.imshow(im,cmap="gray",vmin=0,vmax=255); a.axis("off")
        if u=="62": a.add_patch(Rectangle((.825*W,.775*Hh),.135*W,.155*Hh,fc="#4a4a4a",ec="none"))   # covers the clinic logo
        a.set_title(f"{'ABCDEF'[i*2+j]}  {t}",loc="left",fontsize=9,pad=3)
        if i==0: [box(a,(r[1]-r[3]/2)*W,(r[2]-r[4]/2)*Hh,(r[1]+r[3]/2)*W,(r[2]+r[4]/2)*Hh,r[0],"#0b7a4b") for r in L[u]]
        else:
            d=pd.read_csv(f"{R}/runs/{'A2' if i==1 else 'A7'}_r0_f{fd}/preds_test.csv.gz"); d=d[(d.img.astype(str)==u)&(d.conf>=.25)]
            for q in d.itertuples(): box(a,q.x0,q.y0,q.x1,q.y1,q.cls,B if q.tp else OR,"-" if q.tp else "--")
            print(u,t,"fold",fd,[(CODE[q.cls],round(q.conf,2),q.tp) for q in d.itertuples()])
h=[plt.Line2D([],[],color=c,ls=l,lw=1.6) for c,l in (("#0b7a4b","-"),(B,"-"),(OR,"--"))]; f.legend(h,["Reference box","Correct detection","False-positive detection"],ncol=3,loc="lower center",frameon=False,fontsize=8)
f.subplots_adjust(left=.005,right=.995,top=.96,bottom=.05,hspace=.12,wspace=.02); save(f,"fig8")
