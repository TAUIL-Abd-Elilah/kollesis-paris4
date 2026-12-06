"""TH3 (pre-registered): sheet-run thickness inside vs outside tagged fibre ends on 4.8 um crops (crops4). CPU, local."""
import glob,os,json,numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.stats import mannwhitneyu
def otsu(x):
    h,_=np.histogram(x,bins=256,range=(0,256));p=h/h.sum();w=np.cumsum(p);mu=np.cumsum(p*np.arange(256));s=(mu[-1]*w-mu)**2/(w*(1-w)+1e-12);return float(np.argmax(s))
def thick(a):
    p=gaussian_filter1d(a.astype(np.float32),2,axis=2);v=p[p>0]
    if v.size<1000:return None
    tau=otsu(v);b=p>tau;n=b.shape[2];c=n//2;idx=np.arange(n)
    up=np.where(b&(idx>=c),idx,10**4).min(2);dn=np.where(b&(idx<=c),idx,-10**4).max(2)
    anc=np.where(b[...,c],c,np.where((up-c)<=(c-dn),up,dn));ok=abs(anc-c)<=6
    F=~b;end=np.where(F&(idx>anc[...,None]),idx,n).min(2)-1;st=np.where(F&(idx<anc[...,None]),idx,-1).max(2)+1
    T=(end-st+1)*4.8;T=T.astype(np.float32);T[~ok]=np.nan;return T
rows=[]
for f in sorted(glob.glob('C:/VesuviusTemp/kol/crops4/*/*.npy')):
    f=f.replace(chr(92),'/');sc=f.split('/')[-2];kind=os.path.basename(f).split('_')[0];T=thick(np.load(f))
    if T is None:rows.append(dict(sc=sc,kind=kind,D=np.nan,Tin=np.nan));continue
    ti=np.nanmedian(T[52:260]) if np.isfinite(T[52:260]).any() else np.nan;to=np.nanmedian(T[364:458]) if np.isfinite(T[364:458]).any() else np.nan
    rows.append(dict(sc=sc,kind=kind,D=np.log(ti/to) if ti>0 and to>0 else np.nan,Tin=ti,Tout=to))
json.dump(rows,open('D:/Kollesis/x2/th3_rows.json','w'),default=float)
def auc(a,b):
    a=np.array([x for x in a if np.isfinite(x)]);b=np.array([x for x in b if np.isfinite(x)]);u=mannwhitneyu(a,b,alternative='greater');return u.statistic/len(a)/len(b),u.pvalue,len(a),len(b)
g=lambda sc,k,key='D':[r[key] for r in rows if (sc is None or r['sc']==sc) and r['kind']==k]
print('crops',len(rows),'NaN D',sum(not np.isfinite(r['D']) for r in rows))
a,p,n1,n0=auc(g(None,'kol'),g(None,'end'));per={s:auc(g(s,'kol'),g(s,'end'))[0] for s in('0139','1451')}
print(f'PRIMARY pooled kol vs end AUC {a:.3f} p {p:.3g} n {n1}/{n0}; per scroll',{k:round(v,3) for k,v in per.items()},'->','PASS' if a>=.65 and p<.01 and min(per.values())>.5 else 'FAIL')
for sc in('0139','1451',None):
    for x,y in(('kol','end'),('kol','break'),('kol','mid'),('break','end')):
        for key in('D','Tin'):
            a,p,n1,n0=auc(g(sc,x,key),g(sc,y,key));print(f'  {sc or "pooled"} {x} vs {y} {key:3s} AUC {a:.3f} p {p:.3g} n {n1}/{n0}')
for sc in('0139','1451'):print(sc,'median Tin/Tout um by class',{k:(round(float(np.nanmedian(g(sc,k,'Tin'))),1),round(float(np.nanmedian(g(sc,k,'Tout'))),1)) for k in('kol','end','break','mid')})
