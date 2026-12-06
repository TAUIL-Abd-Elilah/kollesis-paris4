import sys,os,json,glob,numpy as np
sys.argv=[sys.argv[0],'none'];exec(open('D:/Kollesis/tools/k5.py').read().split('md=sys.argv[1]')[0])
from sklearn.metrics import roc_auc_score
lo,hi=(float(x) for x in os.environ.get('RNG','10251,11561').split(','))
A,V=[],[]
for f in glob.glob('D:/Kollesis/k3d/l3/*.npz'):
    s=os.path.basename(f)[:-4];z=np.load(f);F=z['F'];W3=int(z['W']);W5=np.load(f'{O}{s}.npy',mmap_mode='r').shape[2]
    m=np.nanmedian(F,0);x5=np.arange(W3)*W5/W3;A.append(arcx(s,x5));V.append(m)
a=np.concatenate(A);v=np.concatenate(V);g=np.isfinite(v);a,v=a[g],v[g]
b=np.arange(0,11600,2.5);i=np.digitize(a,b)-1;c=np.bincount(i,None,len(b));F0=np.bincount(i,v,len(b))/np.maximum(c,1);F0[c==0]=np.nan
np.save('D:/Kollesis/k3d/l3_F0.npy',np.stack([b,F0]))
J=np.array([v_['arc'] for v_ in json.load(open('D:/Kollesis/k3d/gp_arc.json')).values()]);dj=np.min(abs(b[:,None]-J[None]),1)
gp=(b>=10251)&(b<11561)&np.isfinite(F0);pos=gp&(dj<=8);neg=gp&(dj>25)
au=roc_auc_score(np.r_[np.ones(pos.sum()),np.zeros(neg.sum())],np.r_[F0[pos],F0[neg]]);bg=np.median(F0[neg])
ex=np.array([np.nanmax(F0[(abs(b-j)<=8)&gp])-bg for j in J])
print('L3 F0 GP AUC',round(au,3),'join excess',ex.round(2),'n above bg',(ex>0).sum(),'bg sd',np.std(F0[neg]).round(2))
print('P16','PASS' if au>=.85 and (ex>0).sum()>=6 else 'FAIL')
