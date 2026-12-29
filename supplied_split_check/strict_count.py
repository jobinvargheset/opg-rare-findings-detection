"""Files that hold test radiograph 79 itself and not its same-patient copy 134: compares, file by file, how well each of the two agrees with the training image.
usage: python strict_count.py <feat46.pkl> <dataset folder>  -> strict_count.json"""
import sys,json,pickle,os
from verify_containment import match,load,n,np
from mosaic_facts import warpc
from search_features import feat
pkl,U=sys.argv[1:3]; H=os.path.dirname(os.path.abspath(__file__)); T,E,ft,fp=pickle.load(open(pkl,'rb')); N=len(T); R=json.load(open(H+'/containment.json')); T_=[r for r in R if r['set']=='test']
i=[n(e) for e in E].index('79'); A=load(E[i]); o=f'{U}/Original Dataset/134.jpg'; P=load(o); fb=feat(o,0); own=[]; idx={os.path.basename(p):z for z,p in enumerate(T)}
for x in next(r for r in T_ if r['radiograph']=='79')['hits']:
    if x['correlation']<.9: continue
    z=idx[x['file']]; best=[]
    for q,F in ((fp[i],A),(fb,P)): m=max((match(q[1],ft[z+f*N][1],q[0],ft[z+f*N][0])+(f,) for f in (0,1)),key=lambda v:v[0]); best.append((m[0],round(warpc(F,T[z],m[3],m[1],m[2]),3) if m[0]>=8 else 0))
    keep=best[0][1]>best[1][1]; own.append((x['file'],x['radiograph'],best[0],best[1],keep)); print(own[-1])
k={v[0] for v in own if v[4]}; f={x['file'] for r in T_ if r['radiograph']!='79' for x in r['hits'] if x['correlation']>=.9}
print('own',len(k),'files with a test radiograph, strict',len(f|k)); json.dump(dict(own_79=own,n_own_79=len(k),strict_files=len(f|k)),open(H+'/strict_count.json','w'),indent=1)
