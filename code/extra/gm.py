"""Sample lasagna grad_mag (respool, L4 voxels) at spiral mesh nodes -> per-column median profile over arc; GP-join AUC."""
import os,glob,json,numpy as np,tifffile
from sklearn.metrics import roc_auc_score
G='D:/Kollesis/ext/gradmag/';K='C:/VesuviusTemp/kol/';SM='D:/Kollesis/data/smesh/'
T=np.load(G+'table.npy');CH=np.memmap(G+'channel_0.u8',np.uint8,'r')
def samp(zyx):
    q=np.floor(zyx).astype(np.int64);ok=(q>=0).all(1)&(q[:,0]<4737)&(q[:,1]<2044)&(q[:,2]<2044);out=np.full(len(q),np.nan,np.float32)
    qq=q[ok];g=qq//32;r=T[g[:,0],g[:,1],g[:,2]];l=qq%32;has=r>0
    idx=r[has].astype(np.int64)*32768+l[has,0]*1024+l[has,1]*32+l[has,2];v=np.full(len(qq),np.nan,np.float32);v[has]=CH[idx];out[ok]=v;return out
SEG=[os.path.basename(f)[:-4] for f in sorted(glob.glob(K+'k2/*.npy'))][::-1];off=0;AA,VV=[],[]
for s in SEG:
    sa=np.load(f'{K}k2m/arc_{s}.npz')['s'];M=np.stack([tifffile.imread(f'{SM}{s}/{k}.tif') for k in 'xyz'],-1)[::2]
    sc=M.shape[1]/len(sa);ar=off+np.interp(np.arange(M.shape[1])/sc,np.arange(len(sa)),sa);off+=sa[-1]
    ok=(M>0).all(-1);P=M.reshape(-1,3)/4.0;v=samp(P[:,[2,1,0]]).reshape(M.shape[:2]);v[~ok]=np.nan
    AA.append(ar);VV.append(np.nanmedian(v,0));print(s,np.nanmean(v).round(1),flush=True)
a=np.concatenate(AA);v=np.concatenate(VV);g=np.isfinite(v);a,v=a[g],v[g]
b=np.arange(0,11600,2.5);i=np.digitize(a,b)-1;c=np.bincount(i,None,len(b));p=np.bincount(i,v,len(b))/np.maximum(c,1);p[c==0]=np.nan
np.save('D:/Kollesis/k3d/gradmag_prof.npy',np.stack([b,p]))
J=np.array([x['arc'] for x in json.load(open('D:/Kollesis/k3d/gp_arc.json')).values()]);dj=np.min(abs(b[:,None]-J[None]),1);gp=(b>=10251)&(b<11561)&np.isfinite(p)
pos=gp&(dj<=8);neg=gp&(dj>25);print('grad_mag GP AUC',round(roc_auc_score(np.r_[np.ones(pos.sum()),np.zeros(neg.sum())],np.r_[p[pos],p[neg]]),3))
print('per join max-bg',[round(float(np.nanmax(p[abs(b-j)<=8])-np.median(p[neg])),1) for j in J],'bg sd',np.std(p[neg]).round(2))
