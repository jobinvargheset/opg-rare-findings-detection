"""(1) How many of the 558 supplied training files are mosaics, and their geometry; (2) for test/validation images whose partner copy is itself in training: does the mosaic hold the image or its partner?"""
import sys,os,glob,pickle,json,collections
from verify_containment import match,load,n,rd,np
from search_features import feat
from joblib import Parallel,delayed
def orig(U,k):
    q=[p for p in glob.glob(f'{U}/Original Dataset/{k}.*') if p.lower().endswith(('.jpg','.jpeg','.png'))]; return q[0] if q else None
def own(z,p,ka,o,flipz):
    a=feat(o,0); r=max((match(a[1],flipz[f][1],a[0],flipz[f][0])+(f,) for f in(0,1)),key=lambda q:q[0]); k,M,pt,f=r
    if k<8: return z,k,0,None,None,f
    B=load(p); A=load(o); L=np.asarray(M.params); h,w=B.shape; y0,x0=pt.min(0); y1,x1=pt.max(0); ang=np.degrees(np.arctan2(L[1,0],L[0,0])); return z,k,(y1-y0)*(x1-x0)/(h*w),float(np.sqrt(abs(np.linalg.det(L[:2,:2])))),float(ang),f
def warpc(A,p,f,M,pt):
    B=load(p,f); h,w=B.shape; yy,xx=np.mgrid[0:h,0:w]; q=np.round(M.inverse(np.c_[yy.ravel(),xx.ravel()])).astype(int); ok=(q[:,0]>=0)&(q[:,0]<A.shape[0])&(q[:,1]>=0)&(q[:,1]<A.shape[1]); V=np.full(B.size,np.nan); V[ok]=A[q[ok,0],q[ok,1]]; V=V.reshape(B.shape)
    y0,x0=np.maximum(0,pt.min(0).astype(int)); y1,x1=pt.max(0).astype(int); u,v=V[y0:y1,x0:x1].ravel(),B[y0:y1,x0:x1].ravel(); g=~np.isnan(u); return float(np.corrcoef(u[g],v[g])[0,1])
if __name__=='__main__':
    pkl,U=sys.argv[1:3]; T,E,ft,fp=pickle.load(open(pkl,'rb')); N=len(T)
    r=Parallel(n_jobs=8)(delayed(own)(z,T[z],None,orig(U,n(T[z])),(ft[z],ft[z+N])) for z in range(N) if orig(U,n(T[z])))
    sh=np.array([q[2] for q in r]); k=np.array([q[1] for q in r]); print('own radiograph: matches<8',(k<8).sum(),'region share hist',np.histogram(sh,[0,.001,.1,.2,.3,.4,.5,.6,.7,.8,.9,1.01]))
    m=sh<.5; print('mosaic-like (<50%%): %d of %d; per radiograph'%(m.sum(),len(r)),collections.Counter(collections.Counter(n(T[q[0]]) for q,x in zip(r,m) if x).values()))
    print('scale in mosaics',np.percentile([q[3] for q,x in zip(r,m) if x and q[3]],[5,50,95]).round(2),'angle',np.percentile([abs(q[4]) for q,x in zip(r,m) if x and q[3]],[5,50,95]).round(1),'mirrored',np.mean([q[5] for q,x in zip(r,m) if x and q[3]]).round(2))
    print('plain: angle',np.percentile([abs(q[4]) for q,x in zip(r,m) if not x],[5,50,95]).round(1),'scale',np.percentile([q[3] for q,x in zip(r,m) if not x],[5,50,95]).round(2),'mirrored',np.mean([q[5] for q,x in zip(r,m) if not x]).round(2))
    json.dump([dict(file=os.path.basename(T[q[0]]),matches=q[1],share=round(float(q[2]),3)) for q in r],open('own_share.json','w'))
    lab=[len(rd(T[q[0]])) for q in r]; print('boxes per file: mosaic %.1f plain %.1f'%(np.mean([l for l,x in zip(lab,m) if x]),np.mean([l for l,x in zip(lab,m) if not x])))
    for a,b in (('79','134'),('130','67'),('73','94'),('91','72')):
        i=[n(e) for e in E].index(a); A=load(E[i]); o=f'{U}/Original Dataset/{b}.jpg'; P=load(o); fb=feat(o,0); w=[]
        for z in range(N):
            for f in(0,1):
                ka,Ma,pa=match(fp[i][1],ft[z+f*N][1],fp[i][0],ft[z+f*N][0])
                if ka<19 or n(T[z])==b: continue
                kb,Mb,pb=match(fb[1],ft[z+f*N][1],fb[0],ft[z+f*N][0]); w.append((n(T[z]),ka,round(warpc(A,T[z],f,Ma,pa),3),kb,round(warpc(P,T[z],f,Mb,pb),3) if kb>=8 else None))
        print(a,'vs partner',b,w)
