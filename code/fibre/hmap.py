"""Exploratory: fine H-fibre map (38.4 um grid) on a spiral segment band from the FB1 cache. Usage: hmap.py seg arc_lo arc_hi row0 out.png"""
import sys,os,glob,numpy as np,tifffile
from scipy.ndimage import map_coordinates
sys.path.insert(0,'D:/Kollesis/pylib');from vc_delta3d import numcodecs as vnc
K='C:/VesuviusTemp/kol/';CD=K+'fibc/';SM='D:/Kollesis/data/smesh/'
s,alo,ahi,row0,out=sys.argv[1],float(sys.argv[2]),float(sys.argv[3]),int(sys.argv[4]),sys.argv[5]
SEG=[os.path.basename(f)[:-4] for f in sorted(glob.glob(K+'k2/*.npy'))][::-1];off=0
for t in SEG:
    sa=np.load(f'{K}k2m/arc_{t}.npz')['s']
    if t==s:break
    off+=sa[-1]
M=np.stack([tifffile.imread(f'{SM}{s}/{c}.tif') for c in 'xyz'],-1).astype(np.float32);W=M.shape[1];sc=W/len(sa)
ar=off+np.interp(np.arange(W)/sc,np.arange(len(sa)),sa);cols=np.flatnonzero((ar>=alo)&(ar<=ahi));c0,c1=cols.min(),cols.max()
up=5;rr=np.arange(row0*up,(row0+128)*up)/up;cc=np.arange(c0*up,c1*up)/up;R,C=np.meshgrid(rr,cc,indexing='ij')
P=np.stack([map_coordinates(M[...,k],[R,C],order=1) for k in range(3)],-1);dr=np.gradient(P,axis=0);dc=np.gradient(P,axis=1);n=np.cross(dr,dc);n/=np.linalg.norm(n,axis=-1,keepdims=True)+1e-9
valid=(P>0).all(-1);CH={}
def chunk(k):
    if k not in CH:
        fn=f'{CD}{k[0]}_{k[1]}_{k[2]}.bin';CH[k]=np.frombuffer(vnc.Delta3D(quant=1,channel_axis='first').decode(open(fn,'rb').read()),np.uint8).reshape(6,64,64,64)[:3] if os.path.exists(fn) else None
    return CH[k]
Hm=np.zeros(P.shape[:2]);Pm=np.zeros(P.shape[:2]);Dp=np.full(P.shape[:2],np.nan)
best=np.zeros(P.shape[:2])
for o in range(-4,5):
    Q=np.rint((P+o*4*n)/4.0).astype(int)[...,[2,1,0]];Kc=Q//64;q=Q%64;p=np.zeros(P.shape[:2]);L=np.zeros(P.shape[:2])
    for k in {tuple(x) for x in Kc[valid].reshape(-1,3)}:
        a=chunk(k)
        if a is None:continue
        m=valid&(Kc==np.array(k)).all(-1);qq=q[m];v=a[:,qq[:,0],qq[:,1],qq[:,2]];p[m]=v[0];L[m]=np.hypot((v[1]-127.5)/127.5,(v[2]-127.5)/127.5)
    h=np.where(L>=.9,p,0);Pm=np.maximum(Pm,p);upd=h>Hm;Dp[upd&(h>=32)]=o;Hm=np.maximum(Hm,h)
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
fig,ax=plt.subplots(3,1,figsize=(16,9),sharex=True)
ext=[ar[c0],ar[c1],(row0+128)*0.192*2/2,row0*0.192]
ax[0].imshow(Pm,cmap='gray',aspect='auto',extent=ext);ax[0].set_title(f'{s} presence max over -4..4 (all fibres), arc {alo:.0f}-{ahi:.0f} mm')
ax[1].imshow(Hm,cmap='magma',aspect='auto',extent=ext);ax[1].set_title('H-fibre presence max (|(nx,ny)|>=.9)')
im=ax[2].imshow(np.where(Hm>=32,Dp,np.nan),cmap='coolwarm',vmin=-4,vmax=4,aspect='auto',extent=ext);ax[2].set_title('depth offset of max H (L4 voxels, 38.4 um)');plt.colorbar(im,ax=ax[2],fraction=.02)
ax[2].set_xlabel('arc mm');plt.tight_layout();plt.savefig(out,dpi=80);print('saved',out,Pm.shape,'valid',valid.mean().round(2),'H>=32 share %.3f'%(Hm>=32).mean())
