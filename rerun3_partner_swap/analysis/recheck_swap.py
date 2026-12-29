"""Independent recalculation of the partner-swap result: detections are matched again from their coordinates with plain Python, without partner_swap.py."""
import csv,gzip,glob,io,json,os,itertools,collections,statistics as st
from PIL import Image,ImageOps
H=os.path.dirname(os.path.abspath(__file__)); R=H+'/../results/results'; O=glob.glob(H+'/../../dataset/unpacked/*/Dental OPG (Object Detection)/Original Dataset')[0]
D=json.load(open(R+'/draws.json')); G={}
P=[('65','128','82'),('67','130'),('86','102'),('70','87'),('68','85'),('73','94'),('79','134'),('139','229'),('80','97'),('71','90'),('72','91'),('44','185'),('109','114'),('27','31'),('8','56'),('21','43')]
who={i:p[0] for p in P for i in p}; size={}; lab={}
def L(u):
    if u not in lab:
        w,h=ImageOps.exif_transpose(Image.open(f'{O}/{u}.jpg')).size; s=min(1,1280/max(w,h)); w,h=round(w*s),round(h*s); lab[u]=[]
        for l in open(f'{O}/{u}.txt'):
            if l.strip(): c,x,y,a,b=map(float,l.split()[:5]); lab[u].append((int(c),(x-a/2)*w,(y-b/2)*h,(x+a/2)*w,(y+b/2)*h))
    return lab[u]
def iou(a,b): i=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1])); return i/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-i)
S=collections.defaultdict(lambda:collections.defaultdict(list)); T=collections.Counter()
for d,x in itertools.product(range(10),(0,1)):
    A=D[f'd{d}_x{x}']; tr=set(A['pool']); assert not tr&set(A['index'])|(tr&set(A['partner'])) and len(A['partner'])==len(A['unrelated'])==16
    par=dict(zip(A['index'],A['partner'])); assert all(who[u]==who[v] for u,v in par.items())
    f={}
    for c in 'PU':
        q=collections.defaultdict(list)
        for r in csv.DictReader(io.TextIOWrapper(gzip.open(f'{R}/runs/S_{c}_d{d}_x{x}/preds.csv.gz'))):
            if float(r['conf'])>=.25: q[r['img'],int(r['cls'])].append((float(r['conf']),*(float(r[k]) for k in('x0','y0','x1','y1'))))
        for u in A['index']:
            B=[b for b in L(u) if b[0]!=5]; used=set(); hit={}
            for k in {b[0] for b in B}:
                for p in sorted(q[u,k],reverse=True):
                    m=max(((iou(p[1:],b[1:]),i) for i,b in enumerate(B) if b[0]==k and i not in used),default=(0,0))
                    if m[0]>=.5: used.add(m[1])
            has={b[0] for b in L(par[u])}
            for nm,ids in (('all',range(len(B))),('same',[i for i,b in enumerate(B) if b[0] in has]),('not',[i for i,b in enumerate(B) if b[0] not in has])):
                ids=list(ids)
                if ids: n=len(used&set(ids)); f[nm,c,u]=n/len(ids); T[nm,c,'found']+=n; T[nm,c,'boxes']+=len(ids)
    for (nm,c,u),v in f.items():
        if c=='P': S[nm][who[u],x].append(v-f[nm,'U',u])
for nm,s in S.items():
    pt=collections.defaultdict(list); [pt[p].append(st.mean(v)) for (p,x),v in s.items()]; m=[st.mean(v) for v in pt.values()]; o=abs(sum(m)); e=[abs(sum(a*b for a,b in zip(m,t)))>=o-1e-9 for t in itertools.product((1,-1),repeat=len(m))]
    print(nm,'patients',len(m),'mean difference %.4f'%st.mean(m),'p %.4f'%(sum(e)/len(e)),{c:(T[nm,c,'found'],T[nm,c,'boxes']) for c in 'PU'})
