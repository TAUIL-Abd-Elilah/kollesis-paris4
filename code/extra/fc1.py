"""FC1 (pre-registered in NOTES): O14 chain with the F0 face-cue profile instead of the O13 CNN profile."""
import sys,os,json,numpy as np
sys.argv=[sys.argv[0],'none'];exec(open('D:/Kollesis/tools/k5.py').read().split('md=sys.argv[1]')[0])
from scipy.stats import wilcoxon
D='C:/VesuviusTemp/kol/o13/';AR=[l.split() for l in open('C:/VesuviusTemp/kol/o12/arcs.txt') if l.strip()]
b=np.arange(4450,11600,5.0)
def binp(sd):
    a,V,U,DN=prof(sd);i=np.digitize(a,b)-1;ok=(i>=0)&(i<len(b));c=np.bincount(i[ok],None,len(b));s=np.bincount(i[ok],V[ok],len(b))/np.maximum(c,1);s[c==0]=np.nan;return s
_f=np.load('D:/Kollesis/k3d/face_prof.npz');_a,_P=_f['a'],_f['P'];_F0=_P[0:3].mean(0)-_P[3:6].mean(0);_i=np.digitize(_a,b)-1;_ok=(_i>=0)&(_i<len(b))&np.isfinite(_F0)
_c=np.bincount(_i[_ok],None,len(b));P=np.bincount(_i[_ok],_F0[_ok],len(b))/np.maximum(_c,1);P[_c==0]=np.nan  # FC1: F0 profile
# same-angle residual
o_=np.argsort(TH);th=np.interp(b,S_,TH);nb=[]
for j in(-2,-1,1,2):
    aj=np.interp(th+2*np.pi*j,TH[o_],S_[o_],left=np.nan,right=np.nan);k=np.round((aj-b[0])/5).astype(float);ok=np.isfinite(aj)&(k>=0)&(k<len(b))
    v=np.full(len(b),np.nan);v[ok]=P[k[ok].astype(int)];nb.append(v)
R=P-np.nanmean(nb,0)
# void fraction
w=int(round(15/px));AA,VF=[],[]
for s in SEG:
    v=np.load(f'{O}{s}.npy',mmap_mode='r')[4]>0;cs=np.concatenate([np.zeros((v.shape[0],1)),np.cumsum(v,1)],1);xs=np.arange(v.shape[1])
    l_=np.clip(xs-w,0,v.shape[1]);h_=np.clip(xs+w,0,v.shape[1]);cnt=cs[:,h_]-cs[:,l_];has=cnt>0
    f=1-(cnt*has).sum(0)/np.maximum((has*(h_-l_)[None]).sum(0),1);AA.append(arcx(s,xs));VF.append(f)
AA,VF=np.concatenate(AA),np.concatenate(VF);o2=np.argsort(AA);vf=np.interp(b,AA[o2],VF[o2])
R[vf>.10]=np.nan
print('valid bins',np.isfinite(R).mean().round(3))
def win(lo,hi):
    m=(b>=lo)&(b<=hi);return m
def z(m):
    x=R[m];g=np.isfinite(x)
    if g.mean()<.5:return None,None
    xv=x[g];md=np.median(xv);mad=np.median(abs(xv-md))+1e-9;i=np.nanargmax(np.where(m,R,-np.inf));return (xv.max()-md)/mad,b[i]
prev=10353.0;steps=[]
while True:
    zc,nx=z(win(prev-190,prev-140));zk,_=z(win(prev-107,prev-57))
    if zc is None or zk is None:nx=prev-165;steps.append(dict(prev=prev,next=nx,empty=True))
    else:steps.append(dict(prev=prev,next=float(nx),zc=float(zc),zk=float(zk),empty=False))
    prev=steps[-1]['next']
    if prev<=6250:break
for s in steps:print(s)
use=[s for s in steps if not s['empty'] and s['next']>6250]
zc=np.array([s['zc'] for s in use]);zk=np.array([s['zk'] for s in use])
p=wilcoxon(zc,zk,alternative='greater').pvalue
pos=np.array([s['next'] for s in steps if not s['empty'] and s['next']>6250]);ang=np.interp(pos,S_,TH)
Rr=abs(np.mean(np.exp(1j*ang)));n=len(ang);Z=n*Rr**2;pr=np.exp(-Z)*(1+(2*Z-Z**2)/(4*n)-(24*Z-132*Z**2+76*Z**3-9*Z**4)/(288*n**2))
print('n steps',len(use),'chain z median',np.median(zc).round(2),'control z median',np.median(zk).round(2),'Wilcoxon p',round(p,4))
print('Rayleigh R',round(Rr,3),'p',round(float(pr),4))
for lo,hi in((9000,10250),(6250,9000)):
    u=[s for s in use if lo<=s['next']<hi];print('ring',lo,hi,'n',len(u),'zc med',np.median([s['zc'] for s in u]).round(2) if u else None,'zk med',np.median([s['zk'] for s in u]).round(2) if u else None)
print('FC1','PASS' if p<.05 and pr>.05 else 'FAIL')
cand=np.array([7877,7978,8078,8188,8284,8380,8474.]);cp=[s['next'] for s in steps if not s['empty']];print('chain positions within 16 mm of team-example candidates:',[round(x) for x in cp if np.min(abs(cand-x))<=16])
J=np.array([v['arc'] for v in json.load(open('D:/Kollesis/k3d/gp_arc.json')).values()]);J.sort();prev=J[0];hits=[]
for k in range(1,len(J)):
    m=win(prev+140,prev+190);zz,nx=z(m)
    if zz is None:hits.append(None);prev=prev+165;continue
    hits.append(round(float(nx-J[k]),1));prev=nx
print('inward GP sanity chain: error to next join (mm) per step',hits,'hits <=16 mm',sum(1 for h in hits if h is not None and abs(h)<=16),'of',len(hits))
json.dump(steps,open('D:/Kollesis/k3d/fc1_chain.json','w'),indent=0)
