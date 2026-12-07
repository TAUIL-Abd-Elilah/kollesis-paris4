"""FB1 analysis exactly as pre-registered (NOTES 'FB1 pre-registration')."""
import os,glob,json,numpy as np,warnings;warnings.simplefilter('ignore')
from sklearn.metrics import roc_auc_score
K='C:/VesuviusTemp/kol/';OD='D:/Kollesis/k3d/fb1/'
SEG=[os.path.basename(f)[:-4] for f in sorted(glob.glob(K+'k2/*.npy'))][::-1];off=0;AA={k:[] for k in('a','Ps','Pm','Wd','cWd','cPs')};have=[]
def chg(p,W1=26,W2=234):  # TC1-style left/right change on a column profile (mesh columns ~0.192 mm: 5 mm=26, 45 mm=234)
    out=np.full(len(p),np.nan);f=np.isfinite(p);cs=np.r_[0,np.cumsum(np.where(f,p,0))];cn=np.r_[0,np.cumsum(f)]
    for c in range(W2,len(p)-W2):
        nl=cn[c-W1+1]-cn[c-W2];nr=cn[c+W2+1]-cn[c+W1]
        if nl>=.5*(W2-W1+1) and nr>=.5*(W2-W1+1):out[c]=((cs[c+W2+1]-cs[c+W1])/nr-(cs[c-W1+1]-cs[c-W2])/nl)**2
    return out
for s in SEG:
    sa=np.load(f'{K}k2m/arc_{s}.npz')['s'];o0=off;off+=sa[-1];f=f'{OD}{s}.npz'
    if not os.path.exists(f):continue
    z=np.load(f);ok=z['ok'];W=ok.shape[1];sc=W/len(sa);ar=o0+np.interp(np.arange(W)/sc,np.arange(len(sa)),sa);have.append(s)
    col={k:np.where(ok,z[k],np.nan) for k in('Ps','Pm','Wd')};n=ok.sum(0)
    for k in col:
        m=np.nanmedian(col[k],0);m[n<20]=np.nan;AA[k].append(m)
    AA['a'].append(ar);AA['cWd'].append(chg(AA['Wd'][-1]));AA['cPs'].append(chg(AA['Ps'][-1]))
A={k:np.concatenate(v) for k,v in AA.items()};o=np.argsort(A['a']);b=np.arange(0,11600,5.0);i=np.digitize(A['a'][o],b)-1
def bp(x):
    x=x[o];g=np.isfinite(x);c=np.bincount(i[g],None,len(b));s=np.bincount(i[g],x[g],len(b))/np.maximum(c,1);s[c==0]=np.nan;return s
J=np.array([v['arc'] for v in json.load(open('D:/Kollesis/k3d/gp_arc.json')).values()]);dj=np.min(abs(b[:,None]-J[None]),1);g=(b>=10251)&(b<11561)
L=[]
for f in glob.glob(K+'o9/O*.json')+glob.glob(K+'o11/V*.json'):L+=json.load(open(f))['labels']
L=np.array(sorted(set(np.round(L))));L=L[L<10250];lab=np.zeros(len(b),bool)
for l in L:lab|=abs(b-l)<=5
print('segments done',len(have),'of',len(SEG))
res={}
for k in('Ps','Pm','Wd','cPs','cWd'):
    x=bp(A[k]);ok=np.isfinite(x);pos=g&ok&(dj<=8);neg=g&ok&(dj>25)
    ag=roc_auc_score(np.r_[np.ones(pos.sum()),np.zeros(neg.sum())],np.r_[x[pos],x[neg]]) if pos.sum() and neg.sum() else np.nan
    rr=(b<10250)&ok;tp=rr&lab;tn=rr&~lab
    at=roc_auc_score(np.r_[np.ones(tp.sum()),np.zeros(tn.sum())],np.r_[x[tp],x[tn]]) if tp.sum() and tn.sum() else np.nan
    ex=[round(float(np.nanmax(x[abs(b-j)<=8])-np.nanmedian(x[g&(dj>25)])),3) if np.isfinite(x[abs(b-j)<=8]).any() else None for j in J]
    print(f'{k:4s} GP-join AUC {ag:.3f} (pos {pos.sum()} neg {neg.sum()})  tear AUC {at:.3f} (tear bins {tp.sum()}, other {tn.sum()})  excess {ex}  bg sd {np.nanstd(x[g&(dj>25)]):.3f}')
    res[k]=(ag,at)
full=len(have)==len(SEG);ag,at=res['Ps']
print('PRIMARY Ps:',('PASS' if ag>=.80 and at<=.60 else 'FAIL') if full else 'INCOMPLETE (not a verdict)')
np.savez('D:/Kollesis/k3d/fb1_prof.npz',b=b,**{k:bp(A[k]) for k in('Ps','Pm','Wd','cPs','cWd')})
