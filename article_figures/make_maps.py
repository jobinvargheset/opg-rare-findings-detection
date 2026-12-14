"""Rebuild the Eigen-CAM and random maps from the saved models and compare the scores with dras.csv. Run with a Python that has torch and OpenCV."""
import os,json,glob,sys,numpy as np,pandas as pd,cv2
H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,H); import net_replica as N
R=H+"/../rerun2_patient_grouped/results"; O=H+"/../dataset/unpacked/Dental OPG XRAY Dataset/Dental OPG (Object Detection)/Original Dataset"
os.environ["XCD_OUT"]=os.environ["XCD_WORK"]=sys.argv[1]; sys.path.insert(0,H+"/../rerun2_patient_grouped"); import xcd_dental_grouped as X
def image(u):
    im=cv2.imread(f"{O}/{u}.jpg")
    if max(im.shape[:2])>1280: s=1280/max(im.shape[:2]); im=cv2.resize(im,(round(im.shape[1]*s),round(im.shape[0]*s)),interpolation=cv2.INTER_AREA); im=cv2.imdecode(cv2.imencode(".jpg",im,[cv2.IMWRITE_JPEG_QUALITY,95])[1],1)
    return im
if __name__=="__main__":
    out=[]; keep={}
    for f in range(5):
        d=f"{R}/runs/A2_r0_f{f}"; net=N.load(d+"/best.pt"); P=pd.read_csv(d+"/preds_test.csv.gz",dtype={"img":str}); D=pd.read_csv(d+"/dras.csv",dtype={"img":str}); rng=np.random.default_rng(f); k=0
        for u,g in P[(P.tp==1)&(P.conf>=.25)].groupby("img",sort=True):
            im=image(u); c,nh,nw=N.canvas(im); Y=N.forward(net,c); a,r=N.grids(Y[9][0].numpy(),rng); z=(*c.shape[:2],nh,nw,*im.shape[:2]); ca,ra=N.up(a,*z),N.up(r,*z); keep[u]=(f,np.maximum(a,0)/a.max(),r,z)
            for q in g.itertuples():
                b=[q.x0,q.y0,q.x1,q.y1]; t=[q.gx0,q.gy0,q.gx1,q.gy1]; s=D.iloc[k]; k+=1; assert s.img==u; out.append((f,u,q.cls,q.conf,X.dras_one(ca,b,t),s.dras_eigencam,X.dras_one(ra,b,t),s.dras_random))
            if f==0 and len(out)<60:
                B,S=N.heads(net,Y); r_=max(im.shape[:2])/640; best=g.conf.max(); out[-1]+=(float(S.max()),float(N.heads(net,Y,False)[1].max()),best)
        print(f,k,len(D),flush=True)
    T=pd.DataFrame(out,columns=["fold","img","cls","conf","cam","cam_saved","rnd","rnd_saved","o2m_max","o2o_max","saved_max"]); T.to_csv(H+"/figdata/map_check.csv",index=False)
    for a in ("cam","rnd"): e=(T[a]-T[a+"_saved"]).abs(); print(a,"mean",T[a].mean(),T[a+"_saved"].mean(),"abs diff median",e.median(),"95%",e.quantile(.95),"max",e.max())
    print(T.dropna()[["img","o2m_max","o2o_max","saved_max"]].head(12)); import pickle; pickle.dump(keep,open(H+"/figdata/maps.pkl","wb"))
