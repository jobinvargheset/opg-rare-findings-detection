import glob,pandas as pd,numpy as np,itertools,json
R='results/results/'
d=pd.concat([pd.read_csv(f) for f in glob.glob(R+'runs/*/preds_*.csv.gz')]).dropna(subset=['gx0'])
g=d[['img','cls','gx0','gy0','gx1','gy1']].round(1).drop_duplicates()
b=g[g.cls==4]; print('BDC boxes seen',len(b))
for k,v in b.groupby('img'):
    for x,y in itertools.combinations(v.values.tolist(),2):
        w=max(0,min(x[4],y[4])-max(x[2],y[2]))*max(0,min(x[5],y[5])-max(x[3],y[3])); A=(x[4]-x[2])*(x[5]-x[3]);B=(y[4]-y[2])*(y[5]-y[3])
        if w/(A+B-w)>.3: print('same image',k,round(w/(A+B-w),2))
# number of training fractures per fold
f=json.load(open(R+'folds.json')); s=set(g[g.cls==3].img.astype(str)); print('fracture images matched at least once',len(s)); print([sum(u in s for u in f[r][k]['train']) for r in f for k in f[r]])
