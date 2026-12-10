"""D1 analysis, frozen with the pre-registration (NOTES 10 Dec 02:02). One run -> d1/d1_result.txt."""
import json,numpy as np
from scipy.stats import mannwhitneyu,norm
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
E=json.load(open('D:/Kollesis/data/ends3.json'));d=np.load('D:/Kollesis/d1/feats.npz');IDX=d['idx'];F=d['F'];B=np.load('D:/Kollesis/d1/base.npz')
assert (B['idx']==IDX).all()
SC=np.array([E[i]['scroll'] for i in IDX]);K=np.array([E[i]['kind'] for i in IDX]);U=np.array([E[i]['user'] for i in IDX]);Y=(K=='kol').astype(int)
def probe():return make_pipeline(StandardScaler(),LogisticRegression(C=0.1,class_weight='balanced',max_iter=5000))
def mw(s,y):
    p=mannwhitneyu(s[y==1],s[y==0],alternative='greater').pvalue;return roc_auc_score(y,s),p
out=[];Z=[];ok=True
for a,b in(('0139','1451'),('1451','0139')):
    tr=SC==a;te=SC==b
    s=probe().fit(F[tr],Y[tr]).decision_function(F[te]);auc,p=mw(s,Y[te]);Z.append(norm.isf(p))
    sb=probe().fit(B['F'][tr],Y[tr]).decision_function(B['F'][te]);aucb,pb=mw(sb,Y[te])
    kb=np.isin(K[te],['kol','break']);ke=np.isin(K[te],['kol','end'])
    a1=roc_auc_score(Y[te][kb],s[kb]);a2=roc_auc_score(Y[te][ke],s[ke])
    out.append(f'{a}->{b}: AUC {auc:.3f} p {p:.4g} (n kol {Y[te].sum()} / ctrl {(1-Y[te]).sum()}); baseline AUC {aucb:.3f}; kol vs break {a1:.3f}, kol vs end {a2:.3f}')
    ok&=auc>=.70 and auc-aucb>=.05
pc=norm.sf(sum(Z)/np.sqrt(2));ok&=pc<.01
out.append(f'Stouffer combined p {pc:.4g}')
out.append('PRIMARY: '+('PASS' if ok else 'FAIL')+' (bar: both AUC >= .70, combined p < .01, baseline >= .05 lower each way)')
def cv(m):
    y=Y[m];x=F[m];s=np.zeros(m.sum());k=StratifiedKFold(5,shuffle=True,random_state=0)
    for tr,te in k.split(x,y):s[te]=probe().fit(x[tr],y[tr]).decision_function(x[te])
    return roc_auc_score(y,s),y.sum(),len(y)
for name,m in(('0139 5-fold',SC=='0139'),('1451 5-fold',SC=='1451'),("1451 annotator 'kb' 5-fold",(SC=='1451')&(U=='kb'))):
    if Y[m].sum()>=10:a,nk,n=cv(m);out.append(f'secondary {name}: AUC {a:.3f} (kol {nk} of {n})')
users=sorted(set(U));out.append('kol share by annotator: '+', '.join(f'{s}/{u} {Y[(SC==s)&(U==u)].sum()}/{((SC==s)&(U==u)).sum()}' for s in('0139','1451') for u in users if ((SC==s)&(U==u)).sum()))
txt='\n'.join(out);print(txt);open('D:/Kollesis/d1/d1_result.txt','w').write(txt+'\n')
