"""Supplementary Figure S1: flow of radiographs (counts from the dataset check and results/folds.json)."""
import json,os,matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, numpy as np
from matplotlib.patches import FancyBboxPatch
H=os.path.dirname(os.path.abspath(__file__)); F=json.load(open(os.path.join(H,"..","rerun2_patient_grouped","results","folds.json")))
n={k:[len(F[r][f][k]) for r in F for f in F[r]] for k in ("train","val","test")}; assert sum(n["test"])==460
rg=lambda k:f"{min(n[k])} to {max(n[k])}" if min(n[k])!=max(n[k]) else f"{n[k][0]}"
plt.rcParams.update({"font.family":"Arial","font.size":9})
fig,ax=plt.subplots(figsize=(6.3,5.6)); ax.set_xlim(0,10); ax.set_ylim(0,10); ax.axis("off")
def box(x,y,w,h,t,c="#EEF3F8"):
    ax.add_patch(FancyBboxPatch((x-w/2,y-h/2),w,h,boxstyle="round,pad=0.02,rounding_size=0.12",fc=c,ec="#33475B",lw=1)); ax.text(x,y,t,ha="center",va="center",linespacing=1.35)
def arr(a,b): ax.annotate("",b,a,arrowprops=dict(arrowstyle="-|>",color="#33475B",lw=1,shrinkA=0,shrinkB=0))
X=3.3
box(X,9.3,5.6,1.0,"Original radiographs described\nin the dataset record: 232")
box(X,6.9,5.6,1.0,"Radiographs in the object-detection\nfiles: 231")
box(X,4.5,5.6,1.0,"Radiographs included: 230\n(at most 213 patients; 1,189 boxes)")
box(5,1.5,9.4,2.0,f"Five-fold cross-validation by patient, two repeats\nRadiographs in each of the 10 fold runs:\ntraining {rg('train')}; inner validation {rg('val')}; test {rg('test')}")
box(7.9,8.1,3.8,.95,"No image file, only labels:\n1 (number 177)","#FFFFFF"); box(7.9,5.7,3.8,.95,"No label file:\n1 (number 178)","#FFFFFF")
for a,b in ((8.8,7.4),(6.4,5.0),(4.0,2.5)): arr((X,a),(X,b))
for y in (8.1,5.7): arr((X,y),(6.0,y))
fig.savefig(os.path.join(H,"figures","figS1.png"),dpi=300,bbox_inches="tight"); print(n)
