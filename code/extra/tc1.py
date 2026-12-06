"""TC1 (pre-registered in NOTES): kollema texture-change score on the Paris 4 spiral segments. CPU only."""
import sys,os,json,glob,numpy as np
os.environ['CUDA_VISIBLE_DEVICES']='-1'
sys.argv=[sys.argv[0],'none'];exec(open('D:/Kollesis/tools/k5.py').read().split('md=sys.argv[1]')[0])
from scipy.ndimage import gaussian_filter1d as g1
from sklearn.metrics import roc_auc_score
OUT='D:/Kollesis/k3d/tc1_prof.npz';BH,W1,W2=130,65,586
def hp_energy(X,v,axis):
    xv=np.where(v,X,0);num=g1(xv,4,axis=axis,mode='nearest');den=g1(v.astype(np.float32),4,axis=axis,mode='nearest')
    e=(X-num/np.maximum(den,1e-3))**2;e[~v]=np.nan;return e
def seg_desc(s):
    a=np.load(f'{O}{s}.npy',mmap_mode='r');_,H,W=a.shape;nb=H//BH;M=np.full((10,nb,W),np.nan,np.float32)
    for c0 in range(0,W,1024):
        lo,hi=max(0,c0-16),min(W,c0+1024+16);x=np.asarray(a[:,:,lo:hi]).astype(np.float32);v=x[4]>8
        C=x[3:6].mean(0);R=x[0:3].mean(0);V=x[6:9].mean(0)
        maps=[R-C,V-C,x[4]-(x[3]+x[5])/2,x.mean(0)]
        for X in (C,R,V):maps+=[hp_energy(X,v,0),hp_energy(X,v,1)]
        k0=c0-lo;k1=k0+min(1024,W-c0)
        for d,mp in enumerate(maps):
            mp=np.where(v,mp,np.nan)[:nb*BH,k0:k1].reshape(nb,BH,-1);n=np.isfinite(mp).sum(1);m=np.nanmean(mp,1)
            if d>=4:m=np.log(m+1e-3)
            m[n<BH//2]=np.nan;M[d,:,c0:c0+(k1-k0)]=m
    for d in range(10):
        f=M[d][np.isfinite(M[d])]
        if len(f):med=np.median(f);mad=1.4826*np.median(abs(f-med))+1e-6;M[d]=(M[d]-med)/mad
    return M
def change(M,dims):
    _,nb,W=M.shape;Db=np.full((nb,W),np.nan,np.float32)
    Z=M[dims];fin=np.isfinite(Z);Zc=np.concatenate([np.zeros(Z.shape[:2]+(1,)),np.cumsum(np.where(fin,Z,0),2)],2);Nc=np.concatenate([np.zeros(Z.shape[:2]+(1,)),np.cumsum(fin,2)],2)
    c=np.arange(W2,W-W2);Ls,Le,Rs,Re=c-W2,c-W1+1,c+W1,c+W2+1
    nl=Nc[...,Le]-Nc[...,Ls];nr=Nc[...,Re]-Nc[...,Rs];L=(Zc[...,Le]-Zc[...,Ls])/np.maximum(nl,1);R=(Zc[...,Re]-Zc[...,Rs])/np.maximum(nr,1)
    ok=(nl>=.5*(W2-W1+1))&(nr>=.5*(W2-W1+1));d2=np.where(ok,(R-L)**2,np.nan);Db[:,c]=np.nanmean(d2,0)
    nfin=np.isfinite(Db).sum(0);D=np.nanmedian(Db,0);D[nfin<3]=np.nan;return D
if not os.path.exists(OUT):
    AA,DD=[],{k:[] for k in('all','depth','tex')}
    for s in SEG:
        M=seg_desc(s);W=M.shape[2];AA.append(arcx(s,np.arange(W)))
        for k,dims in(('all',list(range(10))),('depth',[0,1,2,3]),('tex',[4,5,6,7,8,9])):DD[k].append(change(M,dims))
        print(s,W,flush=True)
    np.savez(OUT,a=np.concatenate(AA),**{k:np.concatenate(v) for k,v in DD.items()})
z=np.load(OUT);a=z['a'];o=np.argsort(a);a=a[o];b=np.arange(0,11600,5.0);i=np.digitize(a,b)-1
def bp(x):
    x=x[o];g=np.isfinite(x);c=np.bincount(i[g],None,len(b));s=np.bincount(i[g],x[g],len(b))/np.maximum(c,1);s[c==0]=np.nan;return s
J=np.array([v['arc'] for v in json.load(open('D:/Kollesis/k3d/gp_arc.json')).values()]);dj=np.min(abs(b[:,None]-J[None]),1);g=(b>=10251)&(b<11561)
L=[]
for f in glob.glob('C:/VesuviusTemp/kol/o9/O*.json')+glob.glob('C:/VesuviusTemp/kol/o11/V*.json'):L+=json.load(open(f))['labels']
L=np.array(sorted(set(np.round(L))));L=L[L<10250];lab=np.zeros(len(b),bool)
for l in L:lab|=abs(b-l)<=5
res={}
for k in('all','depth','tex'):
    x=bp(z[k]);ok=np.isfinite(x);pos=g&ok&(dj<=8);neg=g&ok&(dj>25)
    ag=roc_auc_score(np.r_[np.ones(pos.sum()),np.zeros(neg.sum())],np.r_[x[pos],x[neg]])
    rr=(b<10250)&ok;tp=rr&lab;tn=rr&~lab;at=roc_auc_score(np.r_[np.ones(tp.sum()),np.zeros(tn.sum())],np.r_[x[tp],x[tn]])
    ex=[round(float(np.nanmax(x[abs(b-j)<=8])-np.nanmedian(x[g&(dj>25)])),2) if np.isfinite(x[abs(b-j)<=8]).any() else None for j in J]
    print(f'{k:5s} GP-join AUC {ag:.3f} (pos {pos.sum()} neg {neg.sum()})  tear AUC {at:.3f} (tear bins {tp.sum()})  per-join excess {ex}  bg sd {np.nanstd(x[g&(dj>25)]):.2f}')
    res[k]=(ag,at)
print('tear labels',len(L));ag,at=res['all'];print('PRIMARY (all dims):','PASS' if ag>=.80 and at<=.60 else 'FAIL')
