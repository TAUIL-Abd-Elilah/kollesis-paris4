"""Exploratory (EYE2 key open; GP = dev): is the join column special in vertical-fibre straightness? Per window column: share of band rows
with V presence (|(nx,ny)|<.4, p>=32) within +-1 px (38 um) of the column, best of small tilts per band; rank of the join column."""
import sys,json,numpy as np
sys.argv=['x'];exec(open('D:/Kollesis/tools/eye2_build.py').read().split('items=[]')[0])
K=json.load(open('D:/Kollesis/blind3/KEY_do_not_open.json'))['key']
def vmaps(s,a0):
    M=MESH[s];H=M.shape[0];ar=AR[s];xs=np.arange(0,WMM,PX);cf=np.interp(a0+xs,ar,np.arange(len(ar)));out=[]
    for r0 in [r for r in range(0,H,256) if r+64<=H]:
        rf=r0+np.arange(0,64,0.2);R,C=np.meshgrid(rf,cf,indexing='ij')
        P=np.stack([map_coordinates(M[...,k],[R,C],order=1) for k in range(3)],-1);vm=np.stack([map_coordinates((M[...,k]>0).astype(np.float32),[R,C],order=1) for k in range(3)],-1).min(-1)>.99
        dr=np.gradient(P,axis=0);dc=np.gradient(P,axis=1);n=np.cross(dr,dc);n/=np.linalg.norm(n,axis=-1,keepdims=True)+1e-9;vv=np.zeros(P.shape[:2])
        for o in range(-4,5):
            Q=np.rint((P+o*4*n)/4.0).astype(int)[...,[2,1,0]];Kc=Q//64;q=Q%64;p=np.zeros(P.shape[:2]);L=np.zeros(P.shape[:2])
            for k in {tuple(x) for x in Kc[vm].reshape(-1,3)}:
                a=chunk(k)
                if a is None:continue
                m=vm&(Kc==np.array(k)).all(-1);qq=q[m];v=a[:,qq[:,0],qq[:,1],qq[:,2]];p[m]=v[0];L[m]=np.hypot((v[1]-127.5)/127.5,(v[2]-127.5)/127.5)
            vv=np.maximum(vv,np.where(L<.4,p,0))
        out.append((vv>=32,vm))
    CH.clear();return out
def straight(V,vm,tilts=np.arange(-8,9,2)):  # tilt in px over the band height (320 rows): +-8 px = +-0.3 mm
    Hh,W=V.shape;best=np.zeros(W);Vd=V|np.roll(V,1,1)|np.roll(V,-1,1);rows=np.arange(Hh)
    for t in tilts:
        sh=np.rint(rows*t/Hh).astype(int);cnt=np.zeros(W);val=np.zeros(W)
        for r in range(0,Hh,2):
            cnt+=np.roll(vm[r],-sh[r]);val+=np.roll(Vd[r]&vm[r],-sh[r])
        f=np.where(cnt>=40,val/np.maximum(cnt,1),np.nan);best=np.fmax(best,f)
    return best
SAVE={}
for k in K:
    if 'dropped' in k:continue
    mp=vmaps(k['seg'],k['a0']);S=np.nanmedian(np.stack([straight(V,vm) for V,vm in mp]),0);xs=np.arange(len(S))*PX
    top=np.argsort(-np.nan_to_num(S,nan=-1))[:5];msg=f"{k['id']} {'JOIN' if k['join'] else 'ctrl'} S med {np.nanmedian(S):.3f} p95 {np.nanpercentile(S,95):.3f} max {np.nanmax(S):.3f} at {xs[np.nanargmax(S)]:.1f} mm"
    if k['join']:
        u=k['u'];jx=np.abs(xs-u)<=1.0;sj=np.nanmax(S[jx]);rank=(S>sj).mean();msg+=f" | join@{u:.1f} mm (unflipped) S {sj:.3f} share of cols above {rank:.3f}"
    print(msg,flush=True);SAVE[k['id']]=dict(S=S,join=k['join'],u=k.get('u'))

np.save('D:/Kollesis/k3d/vline_explore.npy',SAVE,allow_pickle=True)
# null: for every position x (step 0.2 mm) in every window, r(x) = share of columns above max S within +-1 mm of x
r_all=[];r_join=[]
for w,d in SAVE.items():
    S=d['S'];xs=np.arange(len(S))*PX;Sf=np.nan_to_num(S,nan=-1)
    for x in np.arange(1,WMM-1,0.2):
        m=np.abs(xs-x)<=1.0;v=np.nanmax(S[m]) if np.isfinite(S[m]).any() else np.nan
        if np.isfinite(v):r_all.append((Sf>v).mean())
    if d['join']:
        m=np.abs(xs-d['u'])<=1.0;r_join.append((Sf>np.nanmax(S[m])).mean())
r_all=np.array(r_all);print('null positions',len(r_all),'P(r<=.025) %.3f  P(r<=.065) %.3f  P(r<=.01) %.3f'%((r_all<=.025).mean(),(r_all<=.065).mean(),(r_all<=.01).mean()))
from scipy.stats import binom
p0=(r_all<=.025).mean();k=sum(1 for r in r_join if r<=.025);print('joins with r<=.025:',k,'of',len(r_join),'binomial P(>=k|p0) %.4f'%binom.sf(k-1,len(r_join),p0))
