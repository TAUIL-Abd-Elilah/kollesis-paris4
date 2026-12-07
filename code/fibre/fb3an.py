"""FB3 analysis exactly as pre-registered (NOTES 'FB3 pre-registration')."""
import json,numpy as np
from scipy.stats import mannwhitneyu
R=json.load(open('D:/Kollesis/x2/fb3_raw.json'));rows=[]
for k,r in R.items():
    t=np.array(r['t']);P=np.array(r['Ps']);ins=(t>=1)&(t<=12);out=(t<=-1)&(t>=-12);near=abs(t)<3
    D=np.median(P[:,ins])-np.median(P[:,out]) if ins.any() and out.any() else np.nan
    rows.append(dict(sc=r['scroll'],kind=r['kind'],D=D,near=np.median(P[:,near]) if near.any() else np.nan))
def auc(a,b):
    a=np.array([x for x in a if np.isfinite(x)]);b=np.array([x for x in b if np.isfinite(x)])
    if not len(a) or not len(b):return np.nan,np.nan,len(a),len(b)
    u=mannwhitneyu(a,b,alternative='greater');return u.statistic/len(a)/len(b),u.pvalue,len(a),len(b)
g=lambda sc,k,key='D':[r[key] for r in rows if (sc is None or r['sc']==sc) and r['kind']==k]
print('items',len(rows),{s:sum(r['sc']==s for r in rows) for s in('1451','0139')},'NaN D',sum(not np.isfinite(r['D']) for r in rows))
a,p,n1,n0=auc(g('1451','kol'),g('1451','end'))
print(f'PRIMARY 1451 kol vs end AUC {a:.3f} p {p:.3g} n {n1}/{n0} ->','PASS' if a>=.65 and p<.01 else 'FAIL')
for sc in('1451','0139',None):
    for x,y in(('kol','end'),('kol','break'),('break','end')):
        for key in('D','near'):
            a,p,n1,n0=auc(g(sc,x,key),g(sc,y,key));print(f'  {sc or "pooled"} {x} vs {y} {key:4s} AUC {a:.3f} p {p:.3g} n {n1}/{n0}')
