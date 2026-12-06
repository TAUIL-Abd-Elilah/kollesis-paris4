"""O15 analysis (pre-registered in NOTES)."""
import sys,os,json,glob,re,numpy as np
sys.argv=[sys.argv[0],'none'];exec(open('D:/Kollesis/tools/k5.py').read().split('md=sys.argv[1]')[0])
from scipy.stats import mannwhitneyu
D='C:/VesuviusTemp/kol/o15/';AR=[l.split() for l in open('C:/VesuviusTemp/kol/o12/arcs.txt') if l.strip()]
for k,_ in AR:
    g=D+f'g_{k}.log'
    if os.path.exists(g):print('GPAUC',k,[l.strip() for l in open(g) if 'GPAUC' in l])
b=np.arange(0,11600,5.0)
def binp(sd):
    a,V,U,DN=prof(sd);i=np.digitize(a,b)-1;ok=(i>=0)&(i<len(b));c=np.bincount(i[ok],None,len(b));s=np.bincount(i[ok],V[ok],len(b))/np.maximum(c,1);s[c==0]=np.nan;return s
P=np.nanmean([binp(D+f's_{k}') for k,_ in AR],0)
o_=np.argsort(TH);th=np.interp(b,S_,TH);nb=[]
for j in(-2,-1,1,2):
    aj=np.interp(th+2*np.pi*j,TH[o_],S_[o_],left=np.nan,right=np.nan);kk=np.round((aj-b[0])/5);ok=np.isfinite(aj)&(kk>=0)&(kk<len(b))
    v=np.full(len(b),np.nan);v[ok]=P[kk[ok].astype(int)];nb.append(v)
R=P-np.nanmean(nb,0)
w=int(round(15/px));AA,VF=[],[]
for s in SEG:
    v=np.load(f'{O}{s}.npy',mmap_mode='r')[4]>0;cs=np.concatenate([np.zeros((v.shape[0],1)),np.cumsum(v,1)],1);xs=np.arange(v.shape[1])
    l_=np.clip(xs-w,0,v.shape[1]);h_=np.clip(xs+w,0,v.shape[1]);cnt=cs[:,h_]-cs[:,l_];has=cnt>0
    f=1-(cnt*has).sum(0)/np.maximum((has*(h_-l_)[None]).sum(0),1);AA.append(arcx(s,xs));VF.append(f)
AA,VF=np.concatenate(AA),np.concatenate(VF);o2=np.argsort(AA);vf=np.interp(b,AA[o2],VF[o2]);R[vf>.10]=np.nan
z=np.load('D:/Kollesis/k3d/face_prof.npz');a,FP=z['a'],z['P'];i=np.digitize(a,b)-1
x=FP[0:3].mean(0)-FP[3:6].mean(0);g=np.isfinite(x)&(i>=0)&(i<len(b));c=np.bincount(i[g],None,len(b));F0=np.bincount(i[g],x[g],len(b))/np.maximum(c,1);F0[c==0]=np.nan
reg=(b>=4450)&(b<10250)&np.isfinite(R)&np.isfinite(F0)
pk=[]
for j in np.argsort(-np.where(reg,R,-np.inf)):
    if not reg[j]:break
    if all(abs(b[j]-q)>=30 for q in pk):pk.append(b[j])
    if len(pk)==35:break
pk=np.array(sorted(pk));ci=np.round((pk-b[0])/5).astype(int);isc=np.zeros(len(b),bool);isc[ci]=True
fc=F0[ci];fr=F0[reg&~isc];p=mannwhitneyu(fc,fr,alternative='greater').pvalue
ang=np.interp(pk,S_,TH);Rr=abs(np.mean(np.exp(1j*ang)));n=len(ang);Z=n*Rr**2;pr=np.exp(-Z)*(1+(2*Z-Z**2)/(4*n)-(24*Z-132*Z**2+76*Z**3-9*Z**4)/(288*n**2))
J=np.array([v['arc'] for v in json.load(open('D:/Kollesis/k3d/gp_arc.json')).values()]);gp=(b>=10251)&(b<11561)&np.isfinite(F0);dj=np.min(abs(b[:,None]-J[None]),1)
jc=np.array([np.nanmax(F0[abs(b-j)<=8]) for j in J]);pc=mannwhitneyu(jc,F0[gp&(dj>25)],alternative='greater').pvalue
print('positive control: GP joins F0 (max within 8 mm)',jc.round(1),'vs GP bg median',np.nanmedian(F0[gp&(dj>25)]).round(2),'p',round(pc,4))
print('candidates',pk.round(0).tolist());print('F0 at candidates median',np.median(fc).round(2),'rest median',np.median(fr).round(2),'MWU p',round(p,4),'frac F0>rest median',np.mean(fc>np.median(fr)).round(2))
d=np.diff(pk);print('spacings',d.round(0).tolist())
print('Rayleigh R',round(Rr,3),'p',round(float(pr),4));print('O15','PASS' if p<.05 and pr>.05 else 'FAIL')
json.dump(dict(cands=pk.tolist(),F0=fc.tolist()),open('D:/Kollesis/k3d/o15_cands.json','w'))
