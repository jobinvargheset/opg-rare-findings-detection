"""For each finding on a copied radiograph: is the same place marked on the other copy, and with which class? Same alignment as label_agreement.py (skimage SIFT, affine RANSAC, IoU at least 0.3)."""
import os,json,glob,sys
H=os.path.dirname(os.path.abspath(__file__)); src=open(H+"/../rerun3_partner_swap/analysis/label_agreement.py",encoding="utf-8").read(); head=src.split("out=[]")[0].replace("H=os.path.dirname(os.path.abspath(__file__));","H=%r;"%(os.path.normpath(H+"/../rerun3_partner_swap/analysis")))
head=head.replace('("65","82"),','').replace('("82","128"),',''); exec(head); res={}; tot={}
for thr in(.3,.5):
    n=dict(same=0,diff=0,one=0); f=dict(n)
    for a,b in G:
        k_,t,m=reg(a,b); ga,gb=C[a][0],C[b][0]; A=[]
        for c,x0,y0,x1,y1 in C[a][1]:
            if m: x0,x1=ga.shape[1]-x1,ga.shape[1]-x0
            z=t(np.array([[x0,y0],[x1,y0],[x1,y1],[x0,y1]])); A.append((c,*z.min(0),*z.max(0)))
        ti=t.inverse; B=C[b][1]; ia=[0<=(r[1]+r[3])/2<gb.shape[1] and 0<=(r[2]+r[4])/2<gb.shape[0] for r in A]; ib=[]
        for r in B: q=ti(np.array([[(r[1]+r[3])/2,(r[2]+r[4])/2]]))[0]; ib.append(0<=q[0]<ga.shape[1] and 0<=q[1]<ga.shape[0])
        I=[i for i,v in enumerate(ia) if v]; J=[j for j,v in enumerate(ib) if v]; M=np.array([[iou(A[i][1:],B[j][1:]) for j in J] for i in I]).reshape(len(I),len(J)); r,c=linear_sum_assignment(-M); P={I[x]:J[y] for x,y in zip(r,c) if M[x,y]>=thr}; Pi={v:k for k,v in P.items()}
        for x,y in P.items():
            s=A[x][0]==B[y][0]; n["same" if s else "diff"]+=1; f["same" if s else "diff"]+=(A[x][0]!=5 or B[y][0]!=5)
        for S_,Z,Qm in((I,A,P),(J,B,Pi)):
            for i in S_:
                if i not in Qm: n["one"]+=1; f["one"]+=Z[i][0]!=5
        if thr==.3:
            for u,Z,Y,Qm,vis in((a,A,B,P,ia),(b,B,A,Pi,ib)):
                for i,z in enumerate(Z):
                    if z[0]!=5: res[f"{u}|{i}"]="outside" if not vis[i] else "not marked" if i not in Qm else "same place, same class" if Y[Qm[i]][0]==z[0] else "same place, other class"
    tot[thr]=dict(all=n,findings=f)
OUT_=os.path.normpath(H+"/../../post_hoc_30Dec2026"); json.dump(res,open(OUT_+"/places.json","w"),indent=1); json.dump(tot,open(OUT_+"/label_agreement_iou.json","w"),indent=1); print(tot); from collections import Counter; print(Counter(res.values()))
