"""EXPLORATORY (after the D1 FAIL, dev scrolls only): kol vs END, probe trained on kol vs end only, LOSO; DINOVOL vs crop-stats baseline; 200 label-permutation null of the margin."""
import numpy as np,json
from an import probe,F,B,SC,K
from sklearn.metrics import roc_auc_score
m=np.isin(K,['kol','end']);rng=np.random.default_rng(0)
def run(y,X):
    r=[]
    for a,b in(('0139','1451'),('1451','0139')):
        tr=m&(SC==a);te=m&(SC==b);r.append(roc_auc_score(y[te],probe().fit(X[tr],y[tr]).decision_function(X[te])))
    return np.array(r)
y=(K=='kol').astype(int);d=run(y,F);bs=run(y,B['F']);print('kol vs end LOSO DINOVOL',d.round(3),'baseline',bs.round(3),'margin',(d-bs).round(3))
X2=np.c_[F,B['F']];print('DINOVOL+baseline',run(y,X2).round(3))
null=[]
for t in range(200):
    yp=y.copy()
    for s in('0139','1451'):
        ix=np.flatnonzero(m&(SC==s));yp[ix]=rng.permutation(y[ix])
    null.append(run(yp,F).min())
print('perm null of min-direction AUC: 95th pct',np.percentile(null,95).round(3),'p',(np.sum(np.array(null)>=d.min())+1)/201)
