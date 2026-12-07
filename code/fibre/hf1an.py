"""HF1 analysis exactly as pre-registered (NOTES 'HF1 pre-registration'). Arc/bins/labels identical to fb1an.py."""
import os,glob,json,numpy as np,warnings;warnings.simplefilter('ignore')
from sklearn.metrics import roc_auc_score
K='C:/VesuviusTemp/kol/';OD='D:/Kollesis/k3d/hf1/'
SEG=[os.path.basename(f)[:-4] for f in sorted(glob.glob(K+'k2/*.npy'))][::-1];off=0;AA={k:[] for k in('a','H2','Hs','Vs','Hr','S')};have=[]
def step(d,w1=5,w2=31):  # signed step of the column H-depth profile: median over [c+1,c+6] mm minus [c-6,c-1] mm (mesh col ~0.192 mm)
    out=np.full(len(d),np.nan)
    for c in range(w2,len(d)-w2):
        R=d[c+w1:c+w2+1];L=d[c-w2:c-w1+1];R=R[np.isfinite(R)];L=L[np.isfinite(L)]
        if len(R)>=.5*(w2-w1+1) and len(L)>=.5*(w2-w1+1):out[c]=np.median(R)-np.median(L)
    return out
for s in SEG:
    sa=np.load(f'{K}k2m/arc_{s}.npz')['s'];o0=off;off+=sa[-1];f=f'{OD}{s}.npz'
    if not os.path.exists(f):continue
    z=np.load(f);ok=z['ok'];W=ok.shape[1];sc=W/len(sa);ar=o0+np.interp(np.arange(W)/sc,np.arange(len(sa)),sa);have.append(s);n=ok.sum(0)
    for k in('H2','Hs','Vs','Hr'):
        m=np.nanmean(np.where(ok,z[k],np.nan),0);m[n<20]=np.nan;AA[k].append(m)
    hd=np.where(ok,z['Hd'],np.nan);nd=np.isfinite(hd).sum(0);d=np.nanmedian(hd,0);d[nd<20]=np.nan;AA['S'].append(step(d));AA['a'].append(ar)
A={k:np.concatenate(v) for k,v in AA.items()};o=np.argsort(A['a']);b=np.arange(0,11600,5.0);i=np.digitize(A['a'][o],b)-1
def bp(x):
    x=x[o];g=np.isfinite(x);c=np.bincount(i[g],None,len(b));s=np.bincount(i[g],x[g],len(b))/np.maximum(c,1);s[c==0]=np.nan;return s
J=np.array([v['arc'] for v in json.load(open('D:/Kollesis/k3d/gp_arc.json')).values()]);dj=np.min(abs(b[:,None]-J[None]),1);g=(b>=10251)&(b<11561)
L=[]
for f in glob.glob(K+'o9/O*.json')+glob.glob(K+'o11/V*.json'):L+=json.load(open(f))['labels']
L=np.array(sorted(set(np.round(L))));L=L[L<10250];lab=np.zeros(len(b),bool)
for l in L:lab|=abs(b-l)<=5
print('segments done',len(have),'of',len(SEG));res={}
for k in('H2','Hs','Vs','Hr','S'):
    x=bp(A[k]);ok=np.isfinite(x);pos=g&ok&(dj<=8);neg=g&ok&(dj>25)
    ag=roc_auc_score(np.r_[np.ones(pos.sum()),np.zeros(neg.sum())],np.r_[x[pos],x[neg]]) if pos.sum() and neg.sum() else np.nan
    rr=(b<10250)&ok;tp=rr&lab;tn=rr&~lab
    at=roc_auc_score(np.r_[np.ones(tp.sum()),np.zeros(tn.sum())],np.r_[x[tp],x[tn]]) if tp.sum() and tn.sum() else np.nan
    ex=[round(float(np.nanmax(x[abs(b-j)<=8])-np.nanmedian(x[g&(dj>25)])),3) if np.isfinite(x[abs(b-j)<=8]).any() else None for j in sorted(J)]
    print(f'{k:3s} GP-join AUC {ag:.3f} (pos {pos.sum()} neg {neg.sum()})  tear AUC {at:.3f} (tear bins {tp.sum()}, other {tn.sum()})  excess {ex}  bg sd {np.nanstd(x[g&(dj>25)]):.3f}')
    res[k]=(ag,at)
    if k=='S':
        sj=[round(float(x[np.argmin(abs(b-j))]),2) if np.isfinite(x[np.argmin(abs(b-j))]) else None for j in sorted(J)]
        w=[[round(float(v),2) if np.isfinite(v) else None for v in x[abs(b-j)<=8]] for j in sorted(J)]
        print('   S at the bin nearest each join (offsets, + = H layer deeper toward higher arc):',sj);print('   S within +-8 mm:',w)
        sg=[np.sign(v) for v in sj if v is not None and v!=0];print('   signs +',sum(1 for v in sg if v>0),'-',sum(1 for v in sg if v<0))
full=len(have)==len(SEG);ag,at=res['H2']
print('PRIMARY H2:',('PASS' if ag>=.80 and at<=.60 else 'FAIL') if full else 'INCOMPLETE (not a verdict)')
np.savez('D:/Kollesis/k3d/hf1_prof.npz',b=b,**{k:bp(A[k]) for k in('H2','Hs','Vs','Hr','S')})
