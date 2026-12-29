"""Validation radiographs whose same-film copy is itself a supplied training radiograph (73/94, 91/72, 130/67): is the radiograph itself in some training image, or could every match be the copy?
usage: python strict_valid.py <feat46.pkl> <dataset folder> -> strict_valid.json"""
import sys,json,pickle,os
from verify_containment import match,load,n,np
from mosaic_facts import warpc
from search_features import feat
pkl,U=sys.argv[1:3]; H=os.path.dirname(os.path.abspath(__file__)); T,E,ft,fp=pickle.load(open(pkl,'rb')); N=len(T); R={r['radiograph']:r for r in json.load(open(H+'/containment.json'))}; idx={os.path.basename(p):z for z,p in enumerate(T)}; out={}
for a,b in (('73','94'),('91','72'),('130','67')):
    i=[n(e) for e in E].index(a); A=load(E[i]); o=[p for p in (f'{U}/Original Dataset/{b}.{x}' for x in ('jpg','jpeg','png')) if os.path.exists(p)][0]; P=load(o); fb=feat(o,0); v=[]
    for x in R[a]['hits']:
        if x['correlation']<.9: continue
        z=idx[x['file']]; q=[]
        for g,F in ((fp[i],A),(fb,P)): m=max((match(g[1],ft[z+f*N][1],g[0],ft[z+f*N][0])+(f,) for f in (0,1)),key=lambda w:w[0]); q.append((m[0],round(warpc(F,T[z],m[3],m[1],m[2]),3) if m[0]>=8 else 0))
        v.append((x['radiograph'],q[0],q[1],q[0][1]>q[1][1]))
    out[a]=v; print(a,'copy',b,'own better in',sum(w[3] for w in v),'of',len(v),v)
json.dump(out,open(H+'/strict_valid.json','w'),indent=1)
