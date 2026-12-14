"""Fig. 1 study overview, Fig. 3 repeated patients, Fig. 4 network, Fig. 5 remedies, Fig. S5 network blocks. Drawn in matplotlib; every number and image is real."""
from figcommon import *
import pickle
BL,OR,GR_,PU,YE="#a9cdf3","#f6c2a6","#a6dfc6","#c8c0ee","#f3dc9a"
def overview():
    b=Board(118); hd=lambda x,t,u:(b.text(x,114,t,8.8,fontweight="bold"),b.text(x,110,u,8,MUT))
    hd(24,"1  Data","Public set of photographed films"); hd(86,"2  Patients kept apart","Five folds, two repeats"); hd(147,"3  Training","45 models in seven arms")
    for i,u in enumerate((24,20,27)): b.img(crop(u,.12,.3,.9,.97),3+i*3.5,82-i*5,36,19,z=1+i)
    b.text(24,67,"230 radiographs, at most 213 patients\n1,189 boxes in six classes",8); 
    # fold grid (schematic order of the test fold)
    for r in range(5):
        for c in range(5): q=c==r; x,y=64+c*7.4,100-r*5.6; b.block(x,y,6,3.9,1.2,"#eb6834" if q else BL); 
        b.block(64+((r+1)%5)*7.4,100-r*5.6,1.6,3.9,0.01,"#7d6bd0",z=3)
    for x,c,t in ((62,BL,"Training"),(80,"#7d6bd0","Validation"),(99.5,"#eb6834","Test")): b.poly([(x,71.5),(x+3,71.5),(x+3,74.5),(x,74.5)],c); b.text(x+4,73,t,8,ha="left")
    b.text(86,66.4,"All radiographs of one patient stay together",8)
    for i,(t,c) in enumerate((("YOLO26s (baseline)","#6fb0f2"),("+ repeat-factor sampling (RFS)",OR),("+ copy-paste (CP)",OR),("+ RFS + CP","#eb8a5f"),("YOLO26n, YOLOv8s, YOLO11s","#dcdad2"))): b.block(123,99.5-i*8.2,44,5.9,2.6,c,t,8,b=i in(0,3))
    b.arrow((47,84),(59.5,84)); b.arrow((104.5,84),(120.5,84)); b.arrow((146,64.5),(146,59.5))
    b.a.plot([2,172],[61.8,61.8],color="#e4e3df",lw=.8,zorder=0); b.text(88,56.5,"4  Four questions, fixed in advance, and what was found",8.8,fontweight="bold")
    Q=((BL,"All findings","Do the remedies raise\naverage precision?","0.300 to 0.305","No clear change (P1)"),(OR,"Rare findings","Do they help fractured\ntooth and infection?","0.032 to 0.049","Both stay near zero (P2)"),(PU,"Confidence","Does temperature scaling\nimprove calibration?","0.065 to 0.057","Not significant (P3)"),(GR_,"Saliency maps","Do they point to lesions\nbetter than chance?","0.169 and 0.289","Lower than random map (P4)"))
    for i,(c,h,q,v,a) in enumerate(Q):
        x=3+i*42.9; b.block(x,30.5,37.5,20,2.6,c); b.text(x+18.7,46.8,h,8.6,fontweight="bold"); b.text(x+18.7,38,q,8); b.arrow((x+18.7,30),(x+18.7,26.2)); b.text(x+18.7,22.8,v,11,fontweight="bold"); b.text(x+18.7,18,a,8,MUT)
    b.block(3,3,166,9.5,2.6,"#fbe3d5","Patients matter: when the same data were split by radiograph, 13 of 14 correct detections of rare findings\nby the two main arms were in patients already seen during model development.",8); save(b.f,"fig1")
def repeats():
    b=Board(128); b.panel(2,124.5,"A","One radiograph, two copies in the dataset"); b.panel(89,124.5,"B","Two separate exposures of one patient")
    for x,(u,v) in ((2,(139,229)),(89,(21,43))):
        for i,q in enumerate((u,v)): b.img(crop(q,.02,.02,.98,.97),x,82-i*41,83,39); b.text(x+1.5,82-i*41+36.3,f"Radiograph {q}",8,"white",ha="left",bbox=dict(fc="#1f1f1e",ec="none",pad=1.6,alpha=.75))
    b.panel(2,36.5,"C","Where the correct detections of rare findings were (confidence of at least 0.25)")
    d=pd.read_csv(H+"/../analysis/dup_detail.csv"); d=d[d.cls.isin(["Infection","Fractured"])].groupby(["arm","leaked"]).tp.sum(); op=pd.read_csv(A+"/operating_point_conf025.csv"); s=op[op.cls.isin(["Infection","Fractured tooth"])].groupby("arm").tp.sum()
    rows=[("First run, split by radiograph","Baseline",d[("A2",True)],d[("A2",False)]),("","RFS + CP",d[("A7",True)],d[("A7",False)]),("Second run, split by patient","Baseline",0,s["A2"]),("","RFS + CP",0,s["A7"])]; print(rows)
    for k,(h,a,x,y) in enumerate(rows):
        yy=28.2-k*6.4-(1.6 if k>1 else 0); b.text(2,yy,h,8,ha="left",fontweight="bold"); b.text(62,yy,a,8,ha="right")
        for j in range(int(x+y)): b.block(65+j*6.3,yy-2,4.6,4,1.4,O if j<x else B)
        b.text(65+int(x+y)*6.3+1.5,yy,f"{int(x+y)} found",8,ha="left")
    for yy,c,t in ((24,O,"Patient also seen during\nmodel development"),(13,B,"Patient not seen before")): b.block(134,yy-2,4.6,4,1.4,c); b.text(142.5,yy,t,8,ha="left")
    save(b.f,"fig3")
def network():
    b=Board(138); [b.text(x,134,t,8.8,fontweight="bold") for x,t in ((45,"Backbone"),(109,"Neck"),(153,"Head"))]
    M=pickle.load(open(FD+"/maps.pkl","rb")); u="51" if "51" in M else "10"; im=crop(u)
    b.img(im,2,86,25,13); b.text(14.5,83.5,"Radiograph\n640 × 640 × 3",va="top")
    S=[("320 × 320","32",4,36,1.6,32),("160 × 160","128",4,28,3,42),("80 × 80","256",4,20,4.6,53),("40 × 40","256",4,13.5,4.6,65),("20 × 20","512",4,8.5,7.5,78)]
    for i,(g,c,w,h,d,x) in enumerate(S):
        b.block(x,92.5-h/2,w,h,d,["#d3e6fa","#b7d6f7","#8fc0f3","#62a6ec","#3b8ae0"][i]); px,py,va,ha=[(33,116,"bottom","center"),(46,111.6,"bottom","center"),(54.5,79.8,"top","center"),(67.5,84,"top","center"),(86.5,102.8,"bottom","center")][i]; b.text(px,py,f"{g}\n× {c}",8,va=va,ha=ha)
        if i: p=S[i-1]; b.arrow((p[5]+p[2]+p[4]+.3,92.5),(x-.3,92.5))
    b.arrow((27.4,92.5),(31.6,92.5)); b.text(30,67,"Each step: convolution with\nstride 2, Eq. (1), and from the\nsecond step a C3k2 block",8,MUT)
    b.block(78,66,7,8.5,7.5,"#f0945f"); b.text(77,69,"SPPF\nEq. (2)",8,ha="right"); b.arrow((82,87.5),(82,79.6)); b.block(78,48,7,8.5,7.5,"#f7c9a8"); b.text(77,51,"C2PSA\nEq. (3)",8,ha="right"); b.arrow((82,65.4),(82,61.6)); b.text(81.5,45.6,"20 × 20 × 512",8,va="top")
    Y=(116,90,52.5)
    for y,h,t,d in ((116,20*.6,"80 × 80 × 128",3.4),(90,13.5*.65,"40 × 40 × 256",4.6),(52.5,8.5*.7,"20 × 20 × 512",7.5)):
        b.block(120,y-h/2,4.5,h,d,"#8ad3b4"); b.text(126.5,y-h/2-1.6,t,va="top",ha="left"); b.block(144,y-h/2,4.5,h,2.5,"#c8c0ee"); b.block(153.5,y-h/2,4.5,h,2.5,"#9d90df"); b.arrow((125+d,y),(143.4,y)); b.a.plot([160.8,165.5],[y,y],color="#4a4946",lw=1.2,zorder=7)
    b.block(101,85.5,4.5,9,4.6,"#c9ebdd"); b.arrow((93,53),(119.3,53)); b.arrow((103.3,53),(103.3,84.9)); b.arrow((70.8,100.9),(70.8,113),(97,113),(97,92),(100.4,92)); b.arrow((103.8,97.6),(103.8,114),(119.4,114)); b.arrow((58,105.8),(58,124),(94,124),(94,119),(119.4,119))
    b.arrow((110.6,90),(119.3,90)); b.arrow((122.2,109.6),(122.2,97.4)); b.arrow((122.2,85.2),(122.2,60.2))
    b.text(101.3,66,"enlarged ×2",8,MUT,rotation=90); b.text(101.6,104.5,"enlarged ×2",8,MUT,rotation=90); b.text(146.3,128,"Box",8); b.text(155.8,128,"Class",8); b.a.plot([165.5,165.5],[52.5,116],color="#4a4946",lw=1.2,zorder=7); b.arrow((165.5,52.5),(165.5,44.6)); b.text(153,40.2,"Boxes and confidence, Eq. (4);\nnon-maximum suppression",8)
    b.poly([(1.5,1.5),(172.5,1.5),(172.5,34),(1.5,34)],"#fdf1e8","#f0b592",.9,.5); b.text(11,30.3,"Saliency map of one radiograph: Eigen-CAM, Eq. (17)",8.6,ha="left",fontweight="bold"); b.arrow((93,73.5),(96,73.5),(96,38),(8,38),(8,24.4),c="#c65a24")
    g=M[u][1]; gg=np.clip(g/g.max(),0,1); Z=np.load(FD+"/act.npy"); Z=Z[np.linspace(0,len(Z)-1,9).astype(int)][:,np.linspace(0,511,12).astype(int)]; Z=(Z-Z.min(0))/(np.ptp(Z,0)+1e-9)
    for i in range(9):
        for j in range(12): b.poly([(5+j*1.9,8+i*1.75),(6.9+j*1.9,8+i*1.75),(6.9+j*1.9,9.75+i*1.75),(5+j*1.9,9.75+i*1.75)],plt.cm.Blues(.08+.75*Z[i,j]),lw=.3)
    n=gg.size; b.text(16.4,4.8,f"Cells × 512 channels"); b.arrow((29.5,16),(44,16)); b.text(36.7,20.8,"centre and\ndecompose",8)
    for i in range(16): b.poly([(47,8+i),(50.5,8+i),(50.5,9+i),(47,9+i)],plt.cm.inferno(.1+.85*gg.ravel()[int(i*n/16)]),lw=.3)
    b.text(49,4.8,"First component"); b.arrow((52.5,16),(66,16)); b.text(59.3,20.8,"clip and\nreshape",8); hh,ww=gg.shape
    b.a.imshow(gg,extent=(69,102,7.5,7.5+33*hh/ww*.92),cmap="inferno",zorder=3,aspect="auto"); b.text(85.5,4.8,f"{hh} × {ww} map"); b.arrow((104,16),(117,16)); b.text(110.5,20.8,"enlarge and\noverlay",8)
    f,_,_,z=M[u]; ph,pw,nh,nw,h0,w0=z; up=cv2.resize(cv2.resize(gg.astype(np.float32),(pw,ph))[:nh,:nw],(im.shape[1],im.shape[0])); b.img(im,120,7.5,49,22.5); b.img(up,120,7.5,49,22.5,z=3.05,cmap="inferno",alpha=.5); b.text(144.5,4.8,"Map on the radiograph"); save(b.f,"fig4"); print("network example",u,"fold",f+1,gg.shape)
def remedies(tmp):
    d=pd.read_csv(FD+"/shown.csv"); g=d.groupby("cls")[["distinct","shown","pasted","freq","factor"]].mean(); f=plt.figure(figsize=(W,5.55))
    a=f.add_axes([.075,.60,.36,.335]); x=np.linspace(.03,1,300); a.plot(x,np.maximum(1,np.sqrt(.5/x)),color=MUT,lw=1.6); a.set_title("A  Repeat-factor sampling, Eq. (10)",loc="left",fontweight="bold")
    OF={5:(0,7,"center"),2:(6,5,"left"),0:(0,-15,"center"),4:(8,5,"left"),1:(9,3,"left"),3:(9,2,"left")}
    for c in ORD: a.scatter(g.freq[c],g.factor[c],s=44,color=O if c in(1,3) else B,ec="white",zorder=3); a.annotate(CLS[c].replace("Broken-down crown/root","Broken-down crown or root"),(g.freq[c],g.factor[c]),xytext=OF[c][:2],textcoords="offset points",fontsize=8,ha=OF[c][2])
    a.set_xlabel("Share of training radiographs with the class"); a.set_ylabel("Repeat factor"); a.set_xlim(0,1.02); a.set_ylim(.6,3.6); a.grid(color=GR,lw=.7)
    a=f.add_axes([.665,.60,.32,.335]); a.set_title("B  Boxes shown in one epoch",loc="left",fontweight="bold",x=-.51)
    for i,c in enumerate(ORD):
        a.plot([g.distinct[c],g.shown[c]],[i,i],color="#c9c7bf",lw=3,zorder=1); a.scatter(g.distinct[c],i,s=44,color=B,ec="white",zorder=3,label="Different boxes available" if i==0 else None); a.scatter(g.shown[c],i,s=44,color=O,marker="D",ec="white",zorder=3,label="Boxes shown with RFS + CP" if i==0 else None); a.text(g.shown[c]*1.25,i,f"×{g.shown[c]/g.distinct[c]:.1f}",va="center",fontsize=8)
    a.set_xscale("log"); a.set_xlim(5,3000); a.set_yticks(range(6),[CLS[c].replace(" crown/root","\ncrown or root") for c in ORD]); a.invert_yaxis(); a.grid(axis="x",color=GR,lw=.7); a.set_xlabel("Boxes (logarithmic scale)"); a.legend(loc="upper center",bbox_to_anchor=(.25,-.2),ncol=2,fontsize=8,handletextpad=.2,columnspacing=1)
    # C real example from the first training set of the combined arm
    f.text(.012,.435,"C  Copy-paste, Eq. (11): one synthetic training image",fontsize=9,fontweight="bold"); u="20"; s=cv2.imread(f"{tmp}/src/{u}.png",0); c=cv2.imread(f"{tmp}/A7_r0_f0/images/{u}__cp.jpg",0); n=len([l for l in open(f"{O_}/{u}.txt") if l.strip()]); y=np.loadtxt(f"{tmp}/A7_r0_f0/labels/{u}__cp.txt",ndmin=2); hh,ww=s.shape; print("pasted classes",[CLS[int(q)] for q in y[n:,0]])
    for k,(im,t,bb) in enumerate(((s,"Original training radiograph",y[:n]),(c,"Same radiograph with two pasted boxes",y[n:]))):
        a=f.add_axes([.01+k*.495,.035,.485,.365]); a.imshow(im,cmap="gray",vmin=0,vmax=255,aspect="auto"); a.axis("off"); a.text(.015,.95,t,transform=a.transAxes,fontsize=8,color="white",va="top",bbox=dict(fc=INK,ec="none",pad=1.8,alpha=.75))
        for q in bb:
            cc,x,yy,w,h=q; col=B if k==0 else O; a.add_patch(Rectangle(((x-w/2)*ww,(yy-h/2)*hh),w*ww,h*hh,fill=False,ec=col,lw=1.5)); a.text((x-w/2)*ww,(yy+h/2)*hh+10,CLS[int(cc)].split(" ")[0].replace("Broken-down","Crown/root"),fontsize=8,color="white",va="top",bbox=dict(fc=col,ec="none",pad=.9))
    save(f,"fig5")
def blocks():
    b=Board(126); C1,C2,C3,C4="#a9cdf3","#f0945f","#a6dfc6","#c8c0ee"
    def row(y,t,seq,sub): 
        b.panel(2,y+19,*t); x=4
        for i,(w,l,c) in enumerate(seq): b.block(x,y,w,10,2.4,c,l,8); x2=x+w+2.4; x=x2+6.6; 
        e=4+sum(q[0]+9 for q in seq)-6.6
        xs=[4]
        for w,_,_ in seq: xs.append(xs[-1]+w+9)
        for i in range(len(seq)-1): b.arrow((xs[i]+seq[i][0]+2.6,y+5),(xs[i+1]-.4,y+5))
        for (i,j,h,l) in sub: X0=xs[i]+seq[i][0]+5.2; X1=xs[j]+seq[j][0]/2; b.arrow((X0,y+5),(X0,y-h),(X1,y-h),(X1,y-.4),c="#c65a24"); b.text((X0+X1)/2,y-h-2.6,l,8,"#b04416")
        return xs
    row(101,("A","Convolution unit, Eq. (1)"),[(26,"Convolution",C1),(30,"Batch normalisation",C1),(26,"SiLU activation",C1)],())
    row(73,("B","C3k2 block"),[(22,"Convolution,\nsplit in two",C1),(26,"Bottleneck\nblocks",C3),(24,"Join all parts",C4),(22,"Convolution",C1)],((0,2,3.5,"untouched half and each intermediate result"),))
    row(41,("C","Fast spatial pyramid pooling (SPPF), Eq. (2): the layer used for the saliency maps"),[(18,"Convolution",C1),(20,"5 × 5\nmax-pooling",C2),(20,"5 × 5\nmax-pooling",C2),(20,"5 × 5\nmax-pooling",C2),(16,"Join four",C4),(18,"Convolution\n+ input",C1)],((0,4,3.5,"first result and each pooled result"),))
    row(8,("D","C2PSA block, Eq. (3)"),[(22,"Convolution,\nsplit in two",C1),(28,"Self-attention\n+ shortcut",C3),(28,"Feed-forward\n+ shortcut",C3),(16,"Join",C4),(20,"Convolution",C1)],((0,3,3.0,"untouched half"),)); save(b.f,"figS2")
if __name__=="__main__": overview(); repeats(); network(); remedies(sys.argv[1]); blocks()
