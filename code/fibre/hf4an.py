"""HF4 analysis exactly as pre-registered (NOTES 'HF4 pre-registration', 7 Dec 00:20). Reads x2/hf4_raw.json, writes x2/hf4_items.json."""
import json,numpy as np
from scipy.stats import mannwhitneyu
R=json.load(open('D:/Kollesis/x2/hf4_raw.json'));rows=[]
def m(A,t,sel):
    a=A[:,sel].astype(float);a=a[a>=0];return (a.mean(),len(a)) if len(a)>=20 else (np.nan,len(a))
for k,v in R.items():
    t=np.array(v['t']);H=np.array(v['H2']);S=np.array(v['S']);ins=(t>=1)&(t<=8);out=(t<=-1)&(t>=-8)
    hi,ni=m(H,t,ins);ho,no=m(H,t,out);si,_=m(S,t,ins);so,_=m(S,t,out)
    rows.append(dict(item=k,kind=v['kind'],D=hi-ho,AD=abs(hi-ho),DS=si-so,ADS=abs(si-so),hin=hi,hout=ho,sin=si,sout=so,nin=ni,nout=no,sem=v['sem']))
def auc(a,b,alt='greater'):
    a=np.array([x for x in a if np.isfinite(x)]);b=np.array([x for x in b if np.isfinite(x)])
    if not len(a) or not len(b):return np.nan,np.nan,len(a),len(b)
    u=mannwhitneyu(a,b,alternative=alt);return u.statistic/len(a)/len(b),u.pvalue,len(a),len(b)
g=lambda kind,key:[r[key] for r in rows if r['kind']==kind]
print('1451 items',len(rows),'NaN D',sum(not np.isfinite(r['D']) for r in rows))
S=np.array([x for r in rows for x in r['sem']])
if len(S):print(f'semantics on the traced fibre at 9.6 um (middle row, presence>=32): n {len(S)}, |f|>=.9 share {(S[:,0]>=.9).mean():.2f}, median |cos(f, own tangent)| of those {np.median(S[S[:,0]>=.9,1]):.2f}')
a1,p1,n1,n0=auc(g('kol','AD'),g('end','AD'));a2,p2,m1,m0=auc(g('kol','AD'),g('break','AD'));ok=a1>=.65 and p1<.01 and a2>=.55
print(f'PRIMARY HF4 1451 |D| kol vs end AUC {a1:.3f} p {p1:.3g} n {n1}/{n0}; kol vs break AUC {a2:.3f} p {p2:.3g} n {m1}/{m0} ->','PASS' if ok else 'FAIL')
for key in ('AD','D','ADS','DS'):
    for x,y in (('kol','end'),('kol','break'),('break','end')):
        a,p,n1,n0=auc(g(x,key),g(y,key));print(f'  {key:3s} {x} vs {y} AUC {a:.3f} p(greater) {p:.3g} n {n1}/{n0}')
for kd in ('kol','end','break'):
    f=lambda key:np.nanmedian(g(kd,key))
    D=np.array([x for x in g(kd,'D') if np.isfinite(x)])
    print(f'  {kd:5s} median H2 share inside {f("hin"):.3f} outside {f("hout"):.3f} | stack share inside {f("sin"):.3f} outside {f("sout"):.3f} | D>0 share {np.mean(D>0):.2f} (n {len(D)})')
json.dump([{k:v for k,v in r.items() if k!='sem'} for r in rows],open('D:/Kollesis/x2/hf4_items.json','w'))
