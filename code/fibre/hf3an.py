"""HF3 analysis exactly as pre-registered (NOTES 'HF3 pre-registration')."""
import json,numpy as np
from scipy.stats import mannwhitneyu
R=json.load(open('D:/Kollesis/x2/hf3_raw.json'));rows=[]
for k,v in R.items():
    t=np.array(v['t']);H=np.array(v['H2'],float);H[H<0]=np.nan;S=np.array(v['Hs'],float);S[S<0]=np.nan
    def m(A,sel):
        a=A[:,sel];a=a[np.isfinite(a)];return (a.mean(),len(a)) if len(a)>=20 else (np.nan,len(a))
    ins=(t>=1)&(t<=12);out=(t<=-1)&(t>=-12);ni=(t>0)&(t<3);no=(t<0)&(t>-3)
    hi,_=m(H,ins);ho,_=m(H,out);si,_=m(S,ins);so,_=m(S,out);qi,_=m(H,ni);qo,_=m(H,no)
    rows.append(dict(item=k,scroll=v['scroll'],kind=v['kind'],D=hi-ho,Ds=si-so,hin=hi,hout=ho,nin=qi,nout=qo,sem=v['sem']))
def auc(a,b):
    a=np.array([x for x in a if np.isfinite(x)]);b=np.array([x for x in b if np.isfinite(x)])
    if not len(a) or not len(b):return np.nan,np.nan,len(a),len(b)
    u=mannwhitneyu(a,b,alternative='greater');return u.statistic/len(a)/len(b),u.pvalue,len(a),len(b)
g=lambda kind,sc=None,key='D':[r[key] for r in rows if r['kind']==kind and (sc is None or r['scroll']==sc)]
print('items',len(rows),'NaN D',sum(not np.isfinite(r['D']) for r in rows))
for sc in ('1451','0139'):
    S=np.array([x for r in rows if r['scroll']==sc for x in r['sem']]) if any(r['sem'] for r in rows if r['scroll']==sc) else np.zeros((0,2))
    if len(S):print(f'{sc} semantics on the traced fibre (middle row, presence>=32): n {len(S)}, |f|>=.9 share {(S[:,0]>=.9).mean():.2f}, median |cos(f, own tangent)| of those {np.median(S[S[:,0]>=.9,1]):.2f}')
a1,p1,n1,n0=auc(g('kol','1451'),g('end','1451'));a2,p2,m1,m0=auc(g('kol','1451'),g('break','1451'))
ok=a1>=.65 and p1<.01 and a2>=.55
print(f'PRIMARY 1451 kol vs end AUC {a1:.3f} p {p1:.3g} n {n1}/{n0}; kol vs break AUC {a2:.3f} p {p2:.3g} n {m1}/{m0} ->','PASS' if ok else 'FAIL')
for sc in ('1451','0139',None):
    for x,y in (('kol','end'),('kol','break'),('break','end')):
        for key in ('D','Ds'):
            a,p,n1,n0=auc(g(x,sc,key),g(y,sc,key));print(f'  {sc or "pooled"} {x} vs {y} {key:2s} AUC {a:.3f} p {p:.3g} n {n1}/{n0}')
for sc in ('1451','0139'):
    for kd in ('kol','end','break'):
        f=lambda key:np.nanmedian(g(kd,sc,key)) if g(kd,sc,key) else np.nan
        print(f'  {sc} {kd:5s} median H2 share inside {f("hin"):.3f} outside {f("hout"):.3f} | near-tag inside {f("nin"):.3f} outside {f("nout"):.3f} | D {f("D"):+.3f}')
json.dump([{k:v for k,v in r.items() if k!='sem'} for r in rows],open('D:/Kollesis/x2/hf3_items.json','w'))
