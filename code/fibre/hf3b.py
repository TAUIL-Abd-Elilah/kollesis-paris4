"""HF3b analysis exactly as pre-registered: |D| from x2/hf3_items.json (written by hf3an.py)."""
import json,numpy as np
from scipy.stats import mannwhitneyu
R=json.load(open('D:/Kollesis/x2/hf3_items.json'))
def auc(a,b):
    a=np.array([x for x in a if np.isfinite(x)]);b=np.array([x for x in b if np.isfinite(x)])
    if not len(a) or not len(b):return np.nan,np.nan,len(a),len(b)
    u=mannwhitneyu(a,b,alternative='greater');return u.statistic/len(a)/len(b),u.pvalue,len(a),len(b)
g=lambda kind,sc=None:[abs(r['D']) for r in R if r['kind']==kind and (sc is None or r['scroll']==sc) and r['D'] is not None]
a1,p1,n1,n0=auc(g('kol','1451'),g('end','1451'));a2,p2,m1,m0=auc(g('kol','1451'),g('break','1451'))
print(f'PRIMARY HF3b 1451 |D| kol vs end AUC {a1:.3f} p {p1:.3g} n {n1}/{n0}; kol vs break AUC {a2:.3f} p {p2:.3g} n {m1}/{m0} ->','PASS' if a1>=.65 and p1<.01 and a2>=.55 else 'FAIL')
for sc in ('1451','0139',None):
    for x,y in (('kol','end'),('kol','break'),('break','end')):
        a,p,n1,n0=auc(g(x,sc),g(y,sc));print(f'  {sc or "pooled"} {x} vs {y} |D| AUC {a:.3f} p {p:.3g} n {n1}/{n0}')
for sc in ('1451','0139'):
    D=[r['D'] for r in R if r['kind']=='kol' and r['scroll']==sc and r['D'] is not None and np.isfinite(r['D'])];print(f'  {sc} kol D>0 share {np.mean(np.array(D)>0):.2f} (n {len(D)})')
