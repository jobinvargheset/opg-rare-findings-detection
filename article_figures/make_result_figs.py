"""Fig. 6 paired folds and forest plot, Fig. 7 class results with 3D surfaces, Fig. 9 calibration with 3D surface, Fig. 10 saliency with 3D surface, Figs S3-S5."""
from figcommon import *
import pickle,glob
from matplotlib.colors import LinearSegmentedColormap
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.patheffects as pe
ARM={"A1":"YOLO26n","A2":"YOLO26s (baseline)","A3":"YOLOv8s","A4":"YOLO11s","A5":"YOLO26s + RFS","A6":"YOLO26s + CP","A7":"YOLO26s + RFS + CP"}; d=pd.read_csv(R+"/per_run.csv"); BLU=LinearSegmentedColormap.from_list("b",["#f3f8fe","#86b6ef","#2a78d6","#104281"])
ttl=lambda a,t,**k:a.set_title(t,loc="left",fontweight="bold",**k)
def pane(a):
    a.patch.set_alpha(0)
    for x in (a.xaxis,a.yaxis,a.zaxis): x.set_pane_color((.97,.97,.96,1)); x._axinfo["grid"].update(color="#dcdad2",linewidth=.5)
    a.tick_params(labelsize=8,pad=-1)
def fig6():
    f=plt.figure(figsize=(W,5.5))
    for k,(c,t) in enumerate((("map50","A  All six classes (P1)"),("rare_ap50","B  Two rare classes (P2)"))):
        a=f.add_axes([.085+k*.5,.50,.395,.44]); p=d[d.arm.isin(["A2","A7"])].pivot_table(index=["rep","fold"],columns="arm",values=c)
        for (r,_),x in p.iterrows(): a.plot([0,1],[x.A2,x.A7],color="#b5b4ae",lw=1.2,zorder=1,ls="-" if r==0 else "--")
        for j,(q,col) in enumerate((("A2",B),("A7",O))):
            a.scatter([j]*len(p),p[q],s=38,color=col,ec="white",lw=1,zorder=3); m=p[q].mean(); s=-1 if j==0 else 1; a.plot([j+s*.1,j+s*.26],[m,m],color=INK,lw=2); a.text(j+s*.3,m,f"{m:.3f}",ha="right" if j==0 else "left",va="center")
        a.set_xticks([0,1],["Baseline","RFS + CP"]); a.set_xlim(-.75,1.75); a.set_ylim(0,.45); a.grid(axis="y",color=GR,lw=.7); ttl(a,t); a.set_ylabel("Average precision at IoU 0.5")
    S=pd.read_csv(R+"/secondary_tests.csv"); P=pd.read_csv(R+"/primary_tests.csv").set_index("id"); rows=[]
    for q in ("A1","A3","A4","A5","A6"): rows.append((ARM[q],*[S[S.comparison==f"{q} - A2 ({c}, repeat 0)"].iloc[0][["mean_diff","ci_low","ci_high"]] for c in ("map50","rare_ap50")],5))
    rows.append(("YOLO26s + RFS + CP",P.loc["P1",["mean_diff","ci_low","ci_high"]],P.loc["P2",["mean_diff","ci_low","ci_high"]],10))
    for k,t in enumerate(("C  Change from baseline, all classes","D  Change from baseline, rare")):
        a=f.add_axes([.265+k*.39,.085,.32,.31]); a.axvline(0,color=MUT,lw=1,ls=":")
        for i,x in enumerate(rows): m,l,h=[float(v) for v in x[1+k]]; c=O if i==5 else "#8f8d86"; a.plot([l,h],[i,i],color=c,lw=2.4,solid_capstyle="round"); a.scatter(m,i,s=46 if i==5 else 30,color=c,ec="white",zorder=3,marker="D" if i==5 else "o")
        a.set_yticks(range(6),[f"{x[0]} ({x[3]})" for x in rows] if k==0 else [""]*6); a.invert_yaxis(); a.set_xlim(-.1,.1); a.set_xticks([-.1,-.05,0,.05,.1],["−0.10","−0.05","0","0.05","0.10"]); a.grid(axis="x",color=GR,lw=.7); ttl(a,t,x=0 if k else -.765); a.set_xlabel("Difference in average precision (95% CI)")
    save(f,"fig6")
def fig7():
    f=plt.figure(figsize=(W,5.9)); pc=pd.read_csv(A+"/per_class_corrected.csv"); OR_=[CLS[c] for c in ORD]; p=pc.pivot_table(index="arm",columns="cls",values="ap50")[OR_]
    a=f.add_axes([.235,.575,.755,.375]); a.imshow(p,cmap=BLU,vmin=0,vmax=1,aspect="auto"); ttl(a,"A  Average precision by class and training arm",x=-.295)
    for i in range(7):
        for j in range(6): a.text(j,i,f"{p.iloc[i,j]:.2f}",ha="center",va="center",color="white" if p.iloc[i,j]>.4 else INK)
    a.set_xticks(range(6),[f"{CLS[c].replace(' crown/root',chr(10)+'crown or root')}\n(n = {NBOX[c]})" for c in ORD],fontsize=8); a.set_yticks(range(7),[ARM[x] for x in p.index]); a.tick_params(length=0); [s.set_visible(False) for s in a.spines.values()]
    a.set_xticks(np.arange(-.5,6),minor=True); a.set_yticks(np.arange(-.5,7),minor=True); a.grid(which="minor",color="white",lw=2); a.tick_params(which="minor",length=0)
    S=pd.read_csv(FD+"/surface.csv"); S=S[S.arm=="A2"]; f.text(.012,.435,"B  Share of reference boxes found by the baseline, for every confidence and overlap (IoU) threshold",fontsize=9,fontweight="bold")
    for k,c in enumerate((2,4,0,1)):
        a=f.add_axes([-.012+k*.247,-.005,.262,.42],projection="3d",computed_zorder=False); z=S[S.cls==c].pivot_table(index="iou",columns="conf",values="sens"); X,Y=np.meshgrid(z.columns,z.index)
        a.plot_surface(X,Y,z.values,cmap=BLU,vmin=-.1,vmax=.9,rstride=1,cstride=1,ec="white",lw=.25,antialiased=True,zorder=1); v=float(z.loc[.5,.25]); a.scatter([.25],[.5],[v+.015],color=O,s=34,ec="white",zorder=9,depthshade=False)
        a.set_xlim(0,.9); a.set_ylim(.3,.9); a.set_zlim(0,1); a.set_xticks([0,.3,.6,.9]); a.set_yticks([.3,.6,.9]); a.set_zticks([0,.5,1]); a.view_init(24,-52); a.set_box_aspect((1,1,.95),zoom=.86); pane(a)
        a.set_xlabel("Confidence",labelpad=-6,fontsize=8); a.set_ylabel("IoU",labelpad=-6,fontsize=8); a.set_title(CLS[c].replace("Broken-down crown/root","Crown or root")+f"\n{v:.2f} at the marked point",fontsize=8.5,y=.93)
    save(f,"fig7")
def fig9():
    P=pd.concat([pd.read_csv(x) for x in glob.glob(f"{R}/runs/A2_r*_f*/preds_test.csv.gz")]); f=plt.figure(figsize=(W,3.75))
    a1=f.add_axes([.07,.40,.275,.52]); a2=f.add_axes([.07,.13,.275,.21],sharex=a1)
    for c,col,l,mk in (("conf",B,"Before scaling","o"),("conf_T",O,"After scaling","D")):
        i=np.minimum((P[c]*10).astype(int),9); g=P.groupby(i); n=g.size(); ok=n>=10; a1.plot(g[c].mean()[ok],g.tp.mean()[ok],color=col,marker=mk,ms=5.5,lw=1.8,mec="white",label=l); a2.plot(n.index/10+.05,n,color=col,marker=mk,ms=4.5,lw=1.5,mec="white")
    a1.plot([0,1],[0,1],color=MUT,lw=1,ls=":"); a1.set_ylabel("Observed precision"); a1.legend(fontsize=8,loc="upper left",borderaxespad=.1); a2.set_yscale("log"); a2.set_ylabel("Detections"); a2.set_xlabel("Confidence"); ttl(a1,"A  Reliability",x=-.2); a1.tick_params(labelbottom=False); [(q.grid(color=GR,lw=.7),q.set_xlim(0,1)) for q in (a1,a2)]
    a=f.add_axes([.345,-.03,.385,.96],projection="3d",computed_zorder=False); p=np.linspace(.02,.98,60); T=np.linspace(.6,1.8,40); X,Y=np.meshgrid(p,T); g=lambda p,t:1/(1+np.exp(-np.log(p/(1-p))/t)); D_=g(X,Y)-X
    a.plot_surface(X,Y,D_,cmap=LinearSegmentedColormap.from_list("d",["#2a78d6","#f0efec","#eb6834"]),vmin=-.14,vmax=.14,rstride=2,cstride=2,ec="white",lw=.2,alpha=.95,zorder=1)
    t=d[d.arm=="A2"].temperature; [a.plot(p,[q]*len(p),g(p,q)-p+.002,color=INK,lw=.9,zorder=5) for q in t]; a.view_init(26,-60); a.set_box_aspect((1,1,.72),zoom=.86); pane(a); a.set_xlabel("Confidence p",labelpad=-4); a.set_ylabel("Temperature T",labelpad=-4); a.set_zlim(-.16,.16)
    f.text(.385,.936,"B  Change in confidence, Eq. (15)",fontsize=9,fontweight="bold"); print("temperatures",t.min(),t.max(),t.mean())
    b=f.add_axes([.825,.13,.165,.765]); q=d[d.arm=="A2"]; [b.plot([0,1],[x,y],color="#b5b4ae",lw=1.2) for x,y in zip(q.dece_before,q.dece_after)]
    for j,(c,col) in enumerate((("dece_before",B),("dece_after",O))): b.scatter([j]*10,q[c],s=34,color=col,ec="white",zorder=3); m=q[c].mean(); b.text(j,.132,f"{m:.3f}",ha="center",fontweight="bold")
    b.set_xticks([0,1],["Before","After"]); b.set_xlim(-.4,1.4); b.set_ylim(0,.14); b.grid(axis="y",color=GR,lw=.7); b.set_ylabel("D-ECE",labelpad=2); f.text(.755,.936,"C  Error by fold (P3)",fontsize=9,fontweight="bold"); print("dece max",q[["dece_before","dece_after"]].max().to_dict()); save(f,"fig9")
def fig10():
    M=pickle.load(open(FD+"/maps.pkl","rb")); C=pd.read_csv(FD+"/map_check.csv",dtype={"img":str}); s=C.cam.sort_values(); k=s.index[len(s)//2-1]; e=C.loc[k]; u=e.img; fo=int(e.fold); print("median example",u,CLS[int(e.cls)],"conf",e.conf,"cam",e.cam,"rnd",e.rnd,"median",C.cam.median())
    Q=pd.read_csv(f"{R}/runs/A2_r0_f{fo}/preds_test.csv.gz",dtype={"img":str}); Q=Q[(Q.img==u)&(Q.tp==1)&(Q.conf>=.25)]; q=Q.iloc[(Q.conf-e.conf).abs().argmin()]; bx=[q.x0,q.y0,q.x1,q.y1]; gt=[q.gx0,q.gy0,q.gx1,q.gy1]
    im=raw(u); z=M[u][3]; h0,w0=z[4],z[5]; im=cv2.resize(im,(w0,h0)); up=lambda g:cv2.resize(cv2.resize(np.maximum(g,0).astype(np.float32),(z[1],z[0]))[:z[2],:z[3]],(w0,h0)); cam=up(M[u][1]/M[u][1].max()); rnd=up(M[u][2]/M[u][2].max())
    f=plt.figure(figsize=(W,6.3)); a=f.add_axes([.012,.605,.47,.355]); a.imshow(im,cmap="gray",aspect="auto"); a.imshow(cam,cmap="inferno",alpha=.5,aspect="auto"); a.axis("off"); R_=lambda a,b,c,ls="-",lw=1.5:a.add_patch(Rectangle((b[0],b[1]),b[2]-b[0],b[3]-b[1],fill=False,ec=c,lw=lw,ls=ls)); R_(a,gt,"#3ddc97"); R_(a,bx,"white","--"); f.text(.012,.972,"A  Eigen-CAM map on a radiograph",fontsize=9,fontweight="bold")
    a=f.add_axes([.49,.56,.51,.46],projection="3d",computed_zorder=False); st=3; Z=cam[::st,::st]; Y,X=np.mgrid[:Z.shape[0],:Z.shape[1]]*st; g3=np.repeat(cv2.resize(im,(Z.shape[1],Z.shape[0]),interpolation=cv2.INTER_AREA)[...,None]/255.,3,2); w3=np.clip(.2+.6*Z,0,.75)[...,None]; col=np.clip((1-w3)*g3+w3*plt.cm.inferno(.1+.85*Z)[...,:3]*(.55+.75*g3),0,1)
    a.plot_surface(X,Y,Z,facecolors=col,rstride=1,cstride=1,lw=0,antialiased=False,shade=False,zorder=1)
    a.set_ylim(h0,0); a.set_xlim(0,w0); a.set_zlim(0,1); a.view_init(50,-85); a.set_box_aspect((w0/h0,1,.42),zoom=1.5); a.set_axis_off(); a.patch.set_alpha(0); f.text(.51,.972,"B  The same map as a relief (height = saliency)",fontsize=9,fontweight="bold")
    wx,wy=(bx[0]+bx[2])/2,(bx[1]+bx[3])/2; w,h=bx[2]-bx[0],bx[3]-bx[1]; wn=[int(max(0,wx-w)),int(max(0,wy-h)),int(min(w0,wx+w)),int(min(h0,wy+h))]
    for i,(m,t,v) in enumerate(((cam,"C  Eigen-CAM",e.cam),(rnd,"D  Random map",e.rnd))):
        a=f.add_axes([.012+i*.235,.07,.222,.40]); sub=m[wn[1]:wn[3],wn[0]:wn[2]]; on=sub>=np.percentile(sub,80); a.imshow(im[wn[1]:wn[3],wn[0]:wn[2]],cmap="gray",vmin=0,vmax=255,extent=(wn[0],wn[2],wn[3],wn[1]),aspect="auto"); o=np.zeros((*on.shape,4)); o[on]=(.92,.41,.2,.55); a.imshow(o,extent=(wn[0],wn[2],wn[3],wn[1]),aspect="auto")
        yy,xx=np.where(on); rc=[wn[0]+xx.min(),wn[1]+yy.min(),wn[0]+xx.max(),wn[1]+yy.max()]; R_(a,rc,O,"-",2); R_(a,gt,"#3ddc97","-",2); a.set_xlim(wn[0],wn[2]); a.set_ylim(wn[3],wn[1]); a.axis("off"); f.text(.012+i*.235,.515,t,fontsize=9,fontweight="bold"); f.text(.012+i*.235,.487,f"Overlap score {v:.2f}",fontsize=8.5,va="center")
        ii=max(0,min(rc[2],gt[2])-max(rc[0],gt[0]))*max(0,min(rc[3],gt[3])-max(rc[1],gt[1])); ar=lambda b:(b[2]-b[0])*(b[3]-b[1]); print(t,"drawn",round(ii/(ar(rc)+ar(gt)-ii),3),"scored",round(v,3))
    h_=[plt.Line2D([],[],color=c,lw=2,ls=l) for c,l in (("#3ddc97","-"),(O,"-"),("#9a9890","--"))]; f.legend(h_,["Reference box","Rectangle around the top 20% of pixels","Detected box (panel A)"],fontsize=8,loc="lower left",bbox_to_anchor=(0,-.005),ncol=3,columnspacing=1.2,handlelength=1.6)
    D=pd.read_csv(A+"/dras_all.csv"); D=D[D.arm=="A2"]; a=f.add_axes([.56,.125,.425,.365]); bi=np.arange(0,1.01,.04); a.hist(D.dras_eigencam,bi,color=B,alpha=.25); a.hist(D.dras_eigencam,bi,histtype="step",color=B,lw=2); a.hist(D.dras_random,bi,histtype="step",color=O,lw=2); wm=D.window.mean(); a.axvline(wm,color=MUT,ls=":",lw=1.4)
    a.legend([plt.Line2D([],[],color=B,lw=2),plt.Line2D([],[],color=O,lw=2),plt.Line2D([],[],color=MUT,ls=":")],[f"Eigen-CAM (mean {D.dras_eigencam.mean():.3f})",f"Random map (mean {D.dras_random.mean():.3f})",f"Whole window (mean {wm:.3f})"],fontsize=8); a.set_xlabel("Overlap score"); a.set_ylabel("True-positive detections"); a.set_xlim(0,.8); a.grid(axis="y",color=GR,lw=.7); f.text(.51,.515,"E  All 374 detections (P4)",fontsize=9,fontweight="bold"); save(f,"fig10")
def figS3():
    f,ax=plt.subplots(1,3,figsize=(W,2.7))
    for a_,c,l in (("A2",B,"Baseline"),("A7",O,"RFS + CP")):
        C=[]
        for j in d[d.arm==a_].job: t=pd.read_csv(f"{R}/runs/{j}/train_results.csv"); t.columns=t.columns.str.strip(); r=d.set_index("job").loc[j]; x=t.epoch*(r.n_train_orig+r.n_rfs_extra+r.n_cp)/1000; C.append((x.values,t))
        for k,(n,y) in enumerate((("train/box_loss","Training box loss"),("train/cls_loss","Training class loss"),("metrics/mAP50(B)","mAP@0.5, inner validation"))):
            for i,(x,t) in enumerate(C): ax[k].plot(x,t[n],color=c,lw=.9,alpha=.6,label=l if i==0 else None)
            ax[k].set_ylabel(y); ax[k].set_xlabel("Images shown (thousands)"); ax[k].grid(color=GR,lw=.7)
    [ttl(a,t) for a,t in zip(ax,"ABC")]; ax[0].legend(fontsize=8); f.tight_layout(); save(f,"figS3")
def figS4():
    P=pd.read_csv(FD+"/pr.csv"); f,ax=plt.subplots(2,3,figsize=(W,4.5),sharex=True,sharey=True)
    for a,c,l in zip(ax.flat,ORD,"ABCDEF"):
        for m,col,n in (("A2",B,"Baseline"),("A7",O,"RFS + CP")): q=P[(P.arm==m)&(P.cls==c)]; a.plot(q.rec,q.prec,color=col,lw=1.6,label=n); z=q[q.conf>=.25]; len(z) and a.scatter(z.rec.iloc[-1],z.prec.iloc[-1],s=34,color=col,ec="white",zorder=4,clip_on=False)
        ttl(a,f"{l}  {CLS[c].replace('crown/root','crown or root')}"); a.set_xlim(0,1); a.set_ylim(0,1.02); a.grid(color=GR,lw=.7)
    ax[0,0].legend(fontsize=8); [a.set_xlabel("Recall") for a in ax[1]]; [a.set_ylabel("Precision") for a in ax[:,0]]; f.tight_layout(); save(f,"figS4")
def figS5():
    f=plt.figure(figsize=(W,6.5)); o=pd.read_csv(A+"/operating_point_conf025.csv"); OR_=[CLS[c] for c in ORD]
    for a,c,t in zip((f.add_axes([.215,.62,.345,.33]),f.add_axes([.63,.62,.345,.33])),("sens","ppv"),("A  Sensitivity","B  Positive predictive value")):
        for k,(arm,col,l) in enumerate((("A2",B,"Baseline"),("A7",O,"RFS + CP"))):
            for r,mk in ((0,"o"),(1,"D")): q=o[(o.arm==arm)&(o.rep==f"r{r}")].set_index("cls")[c].reindex(OR_); a.scatter(q,np.arange(6)+(-.13 if k==0 else .13),s=34,color=col,marker=mk,ec="white",lw=.8,label=f"{l}, repeat {r+1}",zorder=3,clip_on=False)
        a.set_xlim(0,1); a.set_ylim(5.5,-.5); a.grid(axis="x",color=GR,lw=.7); ttl(a,t); a.set_yticks(range(6),[x.replace("crown/root","crown/root") for x in OR_] if c=="sens" else [""]*6); a.set_xlabel("Proportion")
        if c=="sens": h,l=a.get_legend_handles_labels(); f.legend(h,l,ncol=4,loc="center",bbox_to_anchor=(.55,.545),fontsize=8)
    M=np.load(FD+"/confusion.npy"); ix=ORD+[6]; nm=["Healthy","Impacted","Caries","Crown/root","Infection","Fractured"]
    for k,t in enumerate(("C  Baseline","D  RFS + CP")):
        a=f.add_axes([.125+k*.50,.10,.365,.375]); m=M[k][np.ix_(ix,ix)].astype(float); m[6,6]=np.nan; s=m/np.nansum(m,1,keepdims=True); a.imshow(np.where(np.arange(7)[:,None]==6,np.nan,s),cmap=BLU,vmin=0,vmax=1,aspect="auto")
        for i in range(7):
            for j in range(7):
                if not (i==6 and j==6): a.text(j,i,f"{int(m[i,j]):,}",ha="center",va="center",fontsize=8,color="white" if i<6 and s[i,j]>.45 else INK)
        a.set_xticks(range(7),nm+["Missed"],rotation=40,ha="right",fontsize=8); a.set_yticks(range(7),nm+["No box"],fontsize=8); a.tick_params(length=0); [q.set_visible(False) for q in a.spines.values()]; a.set_xlabel("Detected as"); k==0 and a.set_ylabel("Reference"); ttl(a,t)
    save(f,"figS5")
if __name__=="__main__": [g() for g in (fig6,fig7,fig9,fig10,figS3,figS4,figS5)]
