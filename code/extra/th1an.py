"""TH1 analysis exactly as pre-registered."""
import sys,os,json,numpy as np,warnings;warnings.simplefilter('ignore');os.environ['CUDA_VISIBLE_DEVICES']='-1'
sys.argv=[sys.argv[0],'none'];exec(open('D:/Kollesis/tools/k5.py').read().split('md=sys.argv[1]')[0])
from sklearn.metrics import roc_auc_score
AA,VV=[],{0:[],1:[],2:[]}
for s in SEG:
    f=f'D:/Kollesis/k3d/th1/{s}.npz'
    if not os.path.exists(f):continue
    z=np.load(f);R=z['R'];W3=int(z['W']);W5=np.load(f'{O}{s}.npy',mmap_mode='r').shape[2]
    n=np.isfinite(R[0]).sum(0);a=arcx(s,np.arange(W3)*W5/W3);AA.append(a)
    for k in range(3):m=np.nanmedian(R[k],0);m[n<2]=np.nan;VV[k].append(m)
a=np.concatenate(AA);o=np.argsort(a);a=a[o];b=np.arange(0,11600,5.0);i=np.digitize(a,b)-1
def bp(x):
    x=x[o];g=np.isfinite(x);c=np.bincount(i[g],None,len(b));s=np.bincount(i[g],x[g],len(b))/np.maximum(c,1);s[c==0]=np.nan;return s
J=np.array([v['arc'] for v in json.load(open('D:/Kollesis/k3d/gp_arc.json')).values()]);dj=np.min(abs(b[:,None]-J[None]),1);g=(b>=10251)&(b<11561)
for k,nm in enumerate(('T','M','Bm')):
    x=bp(np.concatenate(VV[k]));ok=np.isfinite(x);pos=g&ok&(dj<=8);neg=g&ok&(dj>25)
    ag=roc_auc_score(np.r_[np.ones(pos.sum()),np.zeros(neg.sum())],np.r_[x[pos],x[neg]])
    ex=[round(float(np.nanmax(x[abs(b-j)<=8])-np.nanmedian(x[g&(dj>25)])),2) if np.isfinite(x[abs(b-j)<=8]).any() else None for j in J]
    print(f'{nm:2s} GP-join AUC {ag:.3f} (pos {pos.sum()} neg {neg.sum()}) excess {ex} bg median {np.nanmedian(x[g&(dj>25)]):.2f} sd {np.nanstd(x[g&(dj>25)]):.2f}')
    if k==0:print('PRIMARY T:','PASS' if ag>=.80 else 'FAIL')
np.savez('D:/Kollesis/k3d/th1_prof.npz',b=b,T=bp(np.concatenate(VV[0])),M=bp(np.concatenate(VV[1])),Bm=bp(np.concatenate(VV[2])))
