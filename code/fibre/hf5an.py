"""HF5 analysis exactly as pre-registered (NOTES 'HF5 pre-registration', 7 Dec 00:25). Reads k3d/hf5_raw.json."""
import json,numpy as np
from scipy.stats import mannwhitneyu
R=json.load(open('D:/Kollesis/k3d/hf5_raw.json'));D={'join':[],'ctrl':[]};DS={'join':[],'ctrl':[]}
def m(x,sel):return x[sel].mean() if sel.sum()>=50 else np.nan
for k,v in sorted(R.items(),key=lambda kv:kv[1]['centre']):
    t=np.abs(np.array(v['t']));H=np.array(v['H2'],float);S=np.array(v['S'],float);near=t<=12;far=(t>=20)&(t<=35)
    d=m(H,near)-m(H,far);ds=m(S,near)-m(S,far);D[v['kind']].append(d);DS[v['kind']].append(ds)
    print(f"  {v['kind']} {v['centre']:.1f}: points {len(t)} (near {near.sum()}, far {far.sum()})  H2 near {m(H,near):.3f} far {m(H,far):.3f} delta {d:+.3f} | S near {m(S,near):.4f} far {m(S,far):.4f} delta {ds:+.4f}")
def auc(a,b):
    a=np.array([x for x in a if np.isfinite(x)]);b=np.array([x for x in b if np.isfinite(x)])
    if not len(a) or not len(b):return np.nan,np.nan,len(a),len(b)
    u=mannwhitneyu(a,b,alternative='greater');return u.statistic/len(a)/len(b),u.pvalue,len(a),len(b)
a,p,n1,n0=auc(D['join'],D['ctrl']);pos=int(np.sum(np.array(D['join'])>0));ok=a>=.80 and p<.05 and pos>=5
print(f'PRIMARY HF5 H2 delta joins vs controls AUC {a:.3f} p {p:.3g} n {n1}/{n0}; delta > 0 at {pos} of {n1} joins ->','PASS' if ok else 'FAIL')
a,p,n1,n0=auc(DS['join'],DS['ctrl']);print(f'  S (H,V,H stack) delta joins vs controls AUC {a:.3f} p {p:.3g}; join deltas > 0: {int(np.sum(np.array(DS["join"])>0))} of {n1}')
