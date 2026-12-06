import json,os,glob,numpy as np,tifffile
from sklearn.metrics import roc_auc_score
from scipy.stats import mannwhitneyu
K='C:/VesuviusTemp/kol/k139/';m=json.load(open('D:/Kollesis/data/s139_map.json'))
res={}
for seg,kind,r,c,d,od,shp,j in m:
    if od!=0 or d>=40:continue
    f=f'{K}{seg}_x1score.npz'
    if not os.path.exists(f):continue
    q=np.load(f);S=q['S'];xs=q['xs'];W5=np.load(f'{K}{seg}.npy',mmap_mode='r').shape[2];col=c*W5/shp[1]
    p=np.nanmedian(S,0);g=np.isfinite(p)
    if g.sum()<10:continue
    w=g&(abs(xs-col)*.0768<=8)
    if not w.any():continue
    e=(p[g]<np.nanmax(p[w])).mean();res.setdefault((kind,j),[]).append(e)
kol=[np.mean(v) for (k,j),v in res.items() if k=='kol'];oth=[np.mean(v) for (k,j),v in res.items() if k!='kol']
print('n kol',len(kol),'n other',len(oth));print('kol e',np.round(kol,2))
au=roc_auc_score(np.r_[np.ones(len(kol)),np.zeros(len(oth))],np.r_[kol,oth]);p=mannwhitneyu(kol,oth,alternative='greater').pvalue
print('AUC',round(au,3),'MWU p',round(p,4),'other median e',np.median(oth).round(2));print('X1','TRANSFER' if au>=.8 and p<.05 else 'NO TRANSFER SHOWN')
