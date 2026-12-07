"""Descriptive check (no join/tear positions used): what do the Paris 4 fibre channels nx,ny and sheet_nx,sheet_ny mean?
Uses only chunks already cached by FB1 (C:/VesuviusTemp/kol/fibc). At mesh nodes, take the max-presence voxel along the normal (-4..4 L4),
compare the decoded 2D vectors with the xy parts of the mesh normal, the horizontal (column) tangent and the vertical (row) tangent."""
import sys,os,numpy as np,tifffile
sys.path.insert(0,'D:/Kollesis/pylib');from vc_delta3d import numcodecs as vnc
CD='C:/VesuviusTemp/kol/fibc/';SM='D:/Kollesis/data/smesh/';s=sys.argv[1] if len(sys.argv)>1 else '20260701183126-w038-045'
have={tuple(int(x) for x in f[:-4].split('_')) for f in os.listdir(CD) if f.endswith('.bin')};print('cached chunks',len(have))
M=np.stack([tifffile.imread(f'{SM}{s}/{c}.tif') for c in 'xyz'],-1).astype(np.float32)[::2];ok=(M>0).all(-1)
dr=np.gradient(M,axis=0);dc=np.gradient(M,axis=1);n=np.cross(dr,dc);n/=np.linalg.norm(n,axis=-1,keepdims=True)+1e-9
th=dc/(np.linalg.norm(dc,axis=-1,keepdims=True)+1e-9);tv=dr/(np.linalg.norm(dr,axis=-1,keepdims=True)+1e-9)
ok&=((np.arange(ok.shape[0])//32)%4==0)[:,None]
r,c=np.nonzero(ok);P0=M[r,c];N=n[r,c]
offs=np.arange(-4,5);Q=np.rint((P0[:,None,:]+offs[None,:,None]*4*N[:,None,:])/4.0).astype(int)[...,[2,1,0]]  # zyx L4
K=Q//64;inc=np.array([[tuple(k) in have for k in kk] for kk in K]).all(1);print('nodes',len(r),'fully cached',inc.sum())
r,c,Q,K=r[inc],c[inc],Q[inc],K[inc]
if len(r)>60000:
    sel=np.random.default_rng(0).choice(len(r),60000,replace=False);r,c,Q,K=r[sel],c[sel],Q[sel],K[sel]
CH={};val=np.zeros((len(r),9,6),np.uint8)
uk=np.unique(K.reshape(-1,3),axis=0);print('chunks to decode',len(uk))
kid={tuple(k):i for i,k in enumerate(uk)}
flat=K.reshape(-1,3);ids=np.array([kid[tuple(k)] for k in flat]);qq=(Q.reshape(-1,3)%64)
out=np.zeros((len(flat),6),np.uint8)
for i,k in enumerate(uk):
    a=np.frombuffer(vnc.Delta3D(quant=1,channel_axis='first').decode(open(f'{CD}{k[0]}_{k[1]}_{k[2]}.bin','rb').read()),np.uint8).reshape(6,64,64,64)
    m=ids==i;q=qq[m];out[m]=a[:,q[:,0],q[:,1],q[:,2]].T
val=out.reshape(len(r),9,6);pres=val[...,0];j=pres.argmax(1);best=val[np.arange(len(r)),j];pm=best[:,0]
sg=lambda v:(v.astype(float)-127.5)/127.5
def u2(v):
    v=v[:,:2];return v/(np.linalg.norm(v,axis=1,keepdims=True)+1e-9)
for thr in (32,64,128):
    m=pm>=thr
    if m.sum()<50:print('thr',thr,'too few');continue
    f=np.stack([sg(best[m,1]),sg(best[m,2])],1);sh=np.stack([sg(best[m,4]),sg(best[m,5])],1)
    Nn=n[r[m],c[m]];Th=th[r[m],c[m]];Tv=tv[r[m],c[m]]
    fu=f/(np.linalg.norm(f,axis=1,keepdims=True)+1e-9);su=sh/(np.linalg.norm(sh,axis=1,keepdims=True)+1e-9)
    cs=lambda A,B:np.abs((A*B).sum(1))
    print(f'presence>={thr}: n {m.sum()}  |f| med {np.median(np.linalg.norm(f,axis=1)):.2f}  |s| med {np.median(np.linalg.norm(sh,axis=1)):.2f}')
    print('   |cos(f, normal_xy)| med %.2f  |cos(f, htan_xy)| med %.2f  |cos(f, vtan_xy)| med %.2f'%(np.median(cs(fu,u2(Nn))),np.median(cs(fu,u2(Th))),np.median(cs(fu,u2(Tv)))))
    print('   |cos(s, normal_xy)| med %.2f  |cos(s, htan_xy)| med %.2f  |cos(s, vtan_xy)| med %.2f'%(np.median(cs(su,u2(Nn))),np.median(cs(su,u2(Th))),np.median(cs(su,u2(Tv)))))
    print('   signed cos(s, normal_xy) med %.2f (mesh normal sign convention)'%np.median((su*u2(Nn)).sum(1)))
    print('   |htan z| med %.2f |vtan z| med %.2f |normal z| med %.2f'%(np.median(abs(Th[:,2])),np.median(abs(Tv[:,2])),np.median(abs(Nn[:,2]))))
    print('   |f| vs |htan_xy| corr %.2f ; best-offset histogram %s'%(np.corrcoef(np.linalg.norm(f,axis=1),np.linalg.norm(Th[:,:2],axis=1))[0,1],np.bincount(j[m],minlength=9)))
# --- binned check: is (nx,ny) the xy part of a 3D unit fibre direction? (H fibres |f|~1 along htan; V fibres |f|~0)
m=pm>=32;f=np.stack([sg(best[m,1]),sg(best[m,2])],1);L=np.linalg.norm(f,axis=1);fu=f/(L[:,None]+1e-9);Th=th[r[m],c[m]]
cosh=np.abs((fu*u2(Th)).sum(1))
for lo,hi in ((0,.2),(.2,.4),(.4,.6),(.6,.8),(.8,.9),(.9,1.01)):
    b=(L>=lo)&(L<hi);print('|f| in [%.1f,%.1f): n %6d  frac %.2f  |cos(f,htan_xy)| med %.2f  frac>0.9 %.2f'%(lo,hi,b.sum(),b.mean(),np.median(cosh[b]) if b.any() else np.nan,(cosh[b]>.9).mean() if b.any() else np.nan))
