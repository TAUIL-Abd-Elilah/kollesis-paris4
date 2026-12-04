"""Angle check. acf.py <scoredir>[,<scoredir2>..] lo hi [lags lo..hi]: 5 mm binned column-score profile, robust z in 1500 mm windows,
autocorrelation over lags 60..260 mm; also mean circumference C (mm per turn) in [lo,hi).
HARM=k removes k angle harmonics per 1500 mm window; NBR=1 subtracts the same-angle score on turns +-1,+-2."""
import sys,os,json
SD=sys.argv[1].split(',');lo,hi=float(sys.argv[2]),float(sys.argv[3])
sys.argv=[sys.argv[0],'none']
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'kollesis.py')).read().split('md=sys.argv[1]')[0])
b=np.arange(lo,hi+5,5);P=[]
for sd in SD:
    a,V,U,DN=prof(sd);r=(a>=lo)&(a<hi);i=np.digitize(a[r],b)-1;s=np.bincount(i,V[r],len(b))/np.maximum(np.bincount(i,None,len(b)),1);s[np.bincount(i,None,len(b))==0]=np.nan
    z=s.copy()
    for w0 in np.arange(lo,hi,1500):
        m=(b>=w0)&(b<w0+1500)&np.isfinite(s)
        if m.sum()>20:md_=np.median(s[m]);z[(b>=w0)&(b<w0+1500)]=(s[(b>=w0)&(b<w0+1500)]-md_)/(1.4826*np.median(abs(s[m]-md_))+1e-9)
    P.append(np.clip(z,-4,6))
z=np.nanmean(P,0);g=np.isfinite(z)
H=int(os.environ.get('HARM','0'))
if H:
    th=np.interp(b,S_,TH)
    for w0 in np.arange(lo,hi,1500):
        m=(b>=w0)&(b<w0+1500);mg=m&g
        X=np.stack([np.ones_like(th)]+[f(k*th) for k in range(1,H+1) for f in (np.cos,np.sin)],1)
        c=np.linalg.lstsq(X[mg],z[mg],rcond=None)[0];z[m]=z[m]-X[m]@c
if os.environ.get('NBR'):
    o_=np.argsort(TH);th=np.interp(b,S_,TH);zz=np.where(g,z,np.nan);nb=[]
    # need neighbours outside [lo,hi): recompute profile on a wider range is skipped; neighbours outside the range count as missing
    for j in(-2,-1,1,2):
        aj=np.interp(th+2*np.pi*j,TH[o_],S_[o_],left=np.nan,right=np.nan);k=np.round((aj-lo)/5);ok=np.isfinite(aj)&(k>=0)&(k<len(b))
        v=np.full(len(b),np.nan);v[ok]=zz[k[ok].astype(int)];nb.append(v)
    z=zz-np.nanmean(nb,0);g=np.isfinite(z)
z=np.where(g,z-np.nanmean(z[g]),0)
lags=np.arange(60,265,5);ac=[]
for L in lags:
    k=L//5;m=g[:-k]&g[k:];ac.append(float(np.sum(z[:-k]*z[k:]*m)/np.sqrt(np.sum(z[:-k]**2*m)*np.sum(z[k:]**2*m))))
t=np.interp([lo,hi],S_,TH);C=(hi-lo)/abs(t[1]-t[0])*2*np.pi
ac=np.array(ac);print(json.dumps(dict(lo=lo,hi=hi,C=round(C,1),best=int(lags[np.argmax(ac)]),acmax=round(ac.max(),3),ac={int(l):round(v,3) for l,v in zip(lags,ac)})))
