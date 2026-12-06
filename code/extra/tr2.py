"""End-line profile: per 2.5 mm arc bin, number of distinct z bands (50 L2 vx) holding a long h-track end; GP AUC; combine with F0."""
import json,numpy as np
from sklearn.metrics import roc_auc_score
z=np.load('D:/Kollesis/k3d/trk_ends.npz');ar,d,E=z['arc'],z['d'],z['E'];ok=d<15;ar,E=ar[ok],E[ok]
b=np.arange(0,11600,2.5);ib=np.digitize(ar,b)-1;zb=(E[:,2]//50).astype(int)
key=np.unique(ib.astype(np.int64)*100000+zb);cnt=np.bincount((key//100000).astype(int),minlength=len(b)).astype(float)
raw=np.bincount(ib,minlength=len(b)).astype(float)
# coverage normaliser: z bands where the mesh exists at this arc ~ use local median smoothing
from scipy.ndimage import median_filter
rel=cnt/np.maximum(median_filter(cnt,81),1)
J=np.array([v['arc'] for v in json.load(open('D:/Kollesis/k3d/gp_arc.json')).values()]);dj=np.min(abs(b[:,None]-J[None]),1)
gp=(b>=10251)&(b<11561)
for nm,x in(('zbands',cnt),('raw',raw),('rel',rel)):
    pos=gp&(dj<=8);neg=gp&(dj>25);au=roc_auc_score(np.r_[np.ones(pos.sum()),np.zeros(neg.sum())],np.r_[x[pos],x[neg]])
    print(nm,'GP AUC',round(au,3),'per join max/bg',[round(float(x[abs(b-j)<=8].max()/max(np.median(x[neg]),1e-9)),2) for j in J])
np.save('D:/Kollesis/k3d/endline.npy',np.stack([b,cnt,rel]))
