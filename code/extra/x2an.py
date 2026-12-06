"""X2 analysis exactly as pre-registered (NOTES 'X2 pre-registration' + amendments)."""
import json,numpy as np;from scipy.stats import mannwhitneyu
D=json.load(open('D:/Kollesis/x2/scores.json'))
def auc(a,b):a,b=np.asarray(a),np.asarray(b);a,b=a[np.isfinite(a)],b[np.isfinite(b)];return mannwhitneyu(a,b).statistic/len(a)/len(b),mannwhitneyu(a,b,alternative='greater').pvalue,len(a),len(b)
rows=[]
for k,d in D.items():
    l=np.array(d['l']);vf=np.array(d['vf']);pct=(l[1:]<l[0]).mean()
    rows.append(dict(sc=d['scroll'],kol=d['kind']=='kol',kind=d['kind'],L=l[0],pct=pct,vf=vf[0],F0=abs(d['F0']),L1=d['l1'][0],L2=d['l2'][0]))
def col(c,m):return [r[c] for r in rows if m(r)]
print('n',len(rows),{s:(sum(r['kol'] for r in rows if r['sc']==s),sum(not r['kol'] for r in rows if r['sc']==s)) for s in('0139','1451')})
a,p,n1,n0=auc(col('L',lambda r:r['kol']),col('L',lambda r:not r['kol']));print(f'PRIMARY pooled L: AUC {a:.3f} p {p:.2g} n {n1}/{n0}  ->',('PASS' if a>=.70 and p<.01 else 'FAIL'))
for s in('0139','1451'):
    for c in('L','pct','F0','vf','L1','L2'):
        a,p,n1,n0=auc(col(c,lambda r:r['kol'] and r['sc']==s),col(c,lambda r:(not r['kol']) and r['sc']==s));print(f'  {s} {c:4s} AUC {a:.3f} p {p:.2g} n {n1}/{n0}')
for c in('pct','F0','vf'):
    a,p,n1,n0=auc(col(c,lambda r:r['kol']),col(c,lambda r:not r['kol']));print(f'  pooled {c} AUC {a:.3f} p {p:.2g}')
for kd in('break','end'):
    a,p,_,_=auc(col('L',lambda r:r['kol']),col('L',lambda r:r['kind']==kd));print(f'  kol vs {kd} AUC {a:.3f} p {p:.2g}')
