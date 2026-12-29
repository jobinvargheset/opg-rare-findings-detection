import json,os,sys,glob,collections,numpy as np
H=os.path.dirname(os.path.abspath(__file__)); R=json.load(open(H+'/containment.json'))
PT=[('65','128','82'),('67','130'),('86','102'),('70','87'),('68','85'),('73','94'),('79','134'),('139','229'),('80','97'),('71','90'),('72','91'),('44','185'),('109','114'),('27','31'),('8','56'),('21','43')]
al=np.concatenate([r['scores'] for r in R]); print('matches histogram',np.histogram(al,[0,1,6,8,10,12,15,20,30,50,100,1000]))
h=[(x['matches'],x['correlation'],r['radiograph'],x['radiograph']) for r in R for x in r['hits']]; print('candidates',len(h),'correlation<0.9:',sorted([q for q in h if q[1]<.9],key=lambda q:q[1])[:40])
print('correlation histogram',np.histogram([q[1] for q in h],[-1,0,.3,.5,.6,.7,.8,.85,.9,.95,1]))
sc={}
for s in('test','valid'):
    Q=[r for r in R if r['set']==s]; cnt=[]; tot=cov=0; by=collections.Counter(); bt=collections.Counter()
    for r in Q:
        g=[x for x in r['hits'] if x['correlation']>=.9]; cnt.append(len(g)); f=set(j for x in g for j in x['boxes'])
        for j,c in enumerate(r['classes']): bt[c]+=1; by[c]+=j in f
        tot+=len(r['classes']); cov+=len(f)
        if len(g)<2 or any(r['radiograph'] in p for p in PT): print(s,r['radiograph'],[(x['radiograph'],x['matches'],x['correlation'],x['region_share'],x['boxes']) for x in r['hits']],len(r['classes']))
    print(s,'images',len(Q),'contained in >=1 training file',sum(c>0 for c in cnt),'files per image median',np.median(cnt),min(cnt),max(cnt),'| boxes also in training',cov,'/',tot,{k:(by[k],bt[k]) for k in sorted(bt)})
files={x['file'] for r in R for x in r['hits'] if x['correlation']>=.9}; print('distinct training files containing a test/valid image',len(files),'of 558; test only',len({x['file'] for r in R if r['set']=='test' for x in r['hits'] if x['correlation']>=.9}))
