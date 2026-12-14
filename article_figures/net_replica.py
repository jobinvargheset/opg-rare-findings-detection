"""Minimal re-implementation of the YOLO26s layers, to load the saved best.pt without the Ultralytics package (structure: Ultralytics 8.4.234)."""
import sys,types,math,numpy as np,torch,torch.nn as nn,torch.nn.functional as F,cv2
M=nn.Module
class Conv(M):
    def forward(s,x): return s.act(s.bn(s.conv(x))) if hasattr(s,"bn") else s.act(s.conv(x))
class DWConv(Conv): pass
class Concat(M):
    def forward(s,x): return torch.cat(x,s.d)
class Bottleneck(M):
    def forward(s,x): y=s.cv2(s.cv1(x)); return x+y if s.add else y
class C3(M):
    def forward(s,x): return s.cv3(torch.cat((s.m(s.cv1(x)),s.cv2(x)),1))
class C3k(C3): pass
class C2f(M):
    def forward(s,x):
        y=list(s.cv1(x).chunk(2,1))
        for m in s.m: y.append(m(y[-1]))
        return s.cv2(torch.cat(y,1))
class C3k2(C2f): pass
class SPPF(M):
    def forward(s,x):
        y=[s.cv1(x)]
        for _ in range(s.n): y.append(s.m(y[-1]))
        z=s.cv2(torch.cat(y,1)); return z+x if s.add else z
class Attention(M):
    def forward(s,x):
        B,C,H,W=x.shape; q,k,v=s.qkv(x).view(B,s.num_heads,s.key_dim*2+s.head_dim,H*W).split([s.key_dim,s.key_dim,s.head_dim],2)
        a=((q*s.scale).transpose(-2,-1)@k).softmax(-1); return s.proj((v@a.transpose(-2,-1)).view(B,C,H,W)+s.pe(v.reshape(B,C,H,W)))
class PSABlock(M):
    def forward(s,x): x=x+s.attn(x); return x+s.ffn(x)
class C2PSA(M):
    def forward(s,x): a,b=s.cv1(x).split((s.c,s.c),1); return s.cv2(torch.cat((a,s.m(b)),1))
class Detect(M): pass
class DetectionModel(M): pass
class Any_(M): pass
def load(path):
    mods={"ultralytics.nn.modules.conv":(Conv,DWConv,Concat),"ultralytics.nn.modules.block":(Bottleneck,C3,C3k,C2f,C3k2,SPPF,Attention,PSABlock,C2PSA),"ultralytics.nn.modules.head":(Detect,),"ultralytics.nn.tasks":(DetectionModel,)}
    for n in ("ultralytics","ultralytics.nn","ultralytics.nn.modules","ultralytics.utils"): sys.modules.setdefault(n,types.ModuleType(n))
    for n,cs in mods.items():
        m=types.ModuleType(n); sys.modules[n]=m
        for c in cs: setattr(m,c.__name__,c)
    k=torch.load(path,map_location="cpu",weights_only=False); return (k.get("ema") or k["model"]).float().eval()
def canvas(img,S=640):
    H,W=img.shape[:2]; r=S/max(H,W); nh,nw=round(H*r),round(W*r); ph,pw=math.ceil(nh/32)*32,math.ceil(nw/32)*32; c=np.full((ph,pw,3),114,np.uint8); c[:nh,:nw]=cv2.resize(img,(nw,nh)); return c,nh,nw
def forward(net,c):
    x=torch.from_numpy(c[...,::-1].copy()).permute(2,0,1)[None].float()/255; Y=[]
    with torch.no_grad():
        for i,m in enumerate(net.model[:-1]):
            f=m.f; z=x if f==-1 else [x if j==-1 else Y[j] for j in f] if isinstance(f,(list,tuple)) else Y[f]; x=m(z); Y.append(x)
    return Y
def heads(net,Y,one2many=True):
    """decoded boxes (canvas pixels) and class scores of one branch"""
    h=net.model[-1]; P=[Y[i] for i in (16,19,22)]; bb,cc=(h.cv2,h.cv3) if one2many else (h.one2one_cv2,h.one2one_cv3); B,S=[],[]
    with torch.no_grad():
        for p,b,c,s in zip(P,bb,cc,(8,16,32)):
            d=b(p)[0].flatten(1).T; z=c(p)[0].flatten(1).T.sigmoid(); gy,gx=torch.meshgrid(torch.arange(p.shape[2])+.5,torch.arange(p.shape[3])+.5,indexing="ij"); a=torch.stack((gx,gy),-1).view(-1,2); B.append(torch.cat((a-d[:,:2],a+d[:,2:]),1)*s); S.append(z)
    return torch.cat(B).numpy(),torch.cat(S).numpy()
def grids(A,rng):
    C,hh,ww=A.shape; m=A.reshape(C,-1).T; c=m-m.mean(0); p=c@np.linalg.svd(c,full_matrices=False)[2][0]
    if np.corrcoef(p,m.sum(1))[0,1]<0: p=-p
    return p.reshape(hh,ww),rng.random((hh,ww))
def up(g,ph,pw,nh,nw,H,W): g=np.maximum(g,0); g=g/(g.max()+1e-9); return cv2.resize(cv2.resize(g.astype(np.float32),(pw,ph))[:nh,:nw],(W,H))
