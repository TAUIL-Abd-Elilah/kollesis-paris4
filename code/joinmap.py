# Join map: candidate kollesis positions along the arc from one score dir (descriptive, no new gate)
import sys,os,json,numpy as np
sys.argv=[sys.argv[0],'none']+sys.argv[1:]
sd,lo,hi,out=sys.argv[2],float(sys.argv[3]),float(sys.argv[4]),sys.argv[5]

src=open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'kollesis.py')).read().split("md=sys.argv[1]")[0]
exec(src)
a,V,U,DN=prof(sd);r=(a>=lo)&(a<hi);a,V,U,DN=a[r],V[r],U[r],DN[r];o=np.argsort(a);a,V,U,DN=a[o],V[o],U[o],DN[o]
# 5 mm bins
b=np.arange(lo,hi+5,5);ix=np.digitize(a,b)-1;bv=np.full(len(b)-1,np.nan);bu=bv.copy();bd=bv.copy()
for i in np.unique(ix):
    m=ix==i;bv[i]=np.median(V[m]);bu[i]=np.median(U[m]);bd[i]=np.median(DN[m])
c=(b[:-1]+b[1:])/2;g=np.isfinite(bv)
# z-score within 1500 mm rings
z=np.full_like(bv,np.nan)
for r0 in np.arange(lo,hi,1500):
    m=g&(c>=r0)&(c<r0+1500)
    if m.sum()>5:z[m]=(bv[m]-np.median(bv[m]))/(1.4826*np.median(abs(bv[m]-np.median(bv[m])))+1e-6)
pk=[];zz=np.where(np.isfinite(z),z,-99)
for i in np.argsort(-zz):
    if zz[i]<2:break
    if all(abs(c[i]-p)>=30 for p in pk):pk.append(c[i])
pk=np.sort(pk)
rows=[dict(arc_mm=float(p),z=float(z[np.argmin(abs(c-p))]),top=float(bu[np.argmin(abs(c-p))]),bot=float(bd[np.argmin(abs(c-p))])) for p in pk]
json.dump(dict(sd=sd,lo=lo,hi=hi,bin_mm=5,profile=dict(arc=c[g].tolist(),v=bv[g].tolist(),z=z[g].tolist()),candidates=rows),open(out,'w'))
print('cands',len(rows),'gaps median',np.median(np.diff(pk)) if len(pk)>1 else None)
