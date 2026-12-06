"""Exploratory: one-face extra brightness (double layer) on the spiral segments. Per column: median over valid rows of 9 depth slabs."""
import sys,os,json,glob,numpy as np
sys.argv=[sys.argv[0],'none'];exec(open('D:/Kollesis/tools/k5.py').read().split('md=sys.argv[1]')[0])
from sklearn.metrics import roc_auc_score
out='D:/Kollesis/k3d/face_prof.npz'
if not os.path.exists(out):
    AA,F=[],[]
    for s in SEG:
        a=np.load(f'{O}{s}.npy',mmap_mode='r');W=a.shape[2];v=np.asarray(a[4])>8;P=np.full((9,W),np.nan,np.float32)
        for c0 in range(0,W,256):
            sl=np.asarray(a[:,:,c0:c0+256]).astype(np.float32);vv=v[:,c0:c0+256];sl[:,~vv]=np.nan
            n=vv.sum(0);m=np.nanmedian(sl,1);m[:,n<50]=np.nan;P[:,c0:c0+256]=m
        AA.append(arcx(s,np.arange(W)));F.append(P);print(s,flush=True)
    np.savez(out,a=np.concatenate(AA),P=np.concatenate(F,1))
z=np.load(out);a,P=z['a'],z['P'];o=np.argsort(a);a,P=a[o],P[:,o]
b=np.arange(0,11600,5.0);i=np.digitize(a,b)-1
def bp(x):
    g=np.isfinite(x);c=np.bincount(i[g],None,len(b));s=np.bincount(i[g],x[g],len(b))/np.maximum(c,1);s[c==0]=np.nan;return s
cen=P[3:6].mean(0);F0=bp(P[0:3].mean(0)-cen);F1=bp(P[6:9].mean(0)-cen);FM=np.fmax(F0,F1);T=bp(P.mean(0))
J=np.array([v['arc'] for v in json.load(open('D:/Kollesis/k3d/gp_arc.json')).values()])
print('GP joins',J)
dj=np.min(abs(b[:,None]-J[None]),1);g=(b>=10251)&(b<11561)
for nm,x in(('F0',F0),('F1',F1),('Fmax',FM),('tot',T)):
    ok=np.isfinite(x);pos=g&ok&(dj<=8);neg=g&ok&(dj>25)
    print(nm,'GP AUC',round(roc_auc_score(np.r_[np.ones(pos.sum()),np.zeros(neg.sum())],np.r_[x[pos],x[neg]]),3),'per join',[round(float(np.nanmax(x[abs(b-j)<=8])-np.nanmedian(x[g&(dj>25)])),1) for j in J])
L=[]
for f in glob.glob('C:/VesuviusTemp/kol/o9/O*.json')+glob.glob('C:/VesuviusTemp/kol/o11/V*.json'):
    L+=json.load(open(f))['labels']
L=np.array(sorted(set(np.round(L))));L=L[L<10250];print('tear labels',len(L))
for nm,x in(('F0',F0),('F1',F1),('Fmax',FM),('tot',T)):
    ok=np.isfinite(x);lab=np.zeros(len(b),bool)
    for l in L:lab|=abs(b-l)<=5
    rr=(b<10250)&ok;pos=rr&lab;neg=rr&~lab
    print(nm,'tear-vs-rest AUC',round(roc_auc_score(np.r_[np.ones(pos.sum()),np.zeros(neg.sum())],np.r_[x[pos],x[neg]]),3))
