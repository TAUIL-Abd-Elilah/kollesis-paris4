"""HF1 sampler (pre-registered in NOTES): two horizontal-fibre layers along the normal, from the FB1 raw-chunk cache only (no network).
-> k3d/hf1/<seg>.npz with per-node H2, Hs, Vs, Hr, Hd, ok on FB1's banded [::2] mesh grid."""
import sys,os,glob,time,numpy as np,tifffile
sys.path.insert(0,'D:/Kollesis/pylib');from vc_delta3d import numcodecs as vnc
K='C:/VesuviusTemp/kol/';CD=K+'fibc/';SM='D:/Kollesis/data/smesh/';OD=os.environ.get('HF1_OD','D:/Kollesis/k3d/hf1/');os.makedirs(OD,exist_ok=True)
SEG=[os.path.basename(f)[:-4] for f in sorted(glob.glob(K+'k2/*.npy'))][::-1]
def normals(M):
    dr=np.gradient(M,axis=0);dc=np.gradient(M,axis=1);n=np.cross(dr,dc);n/=np.linalg.norm(n,axis=-1,keepdims=True)+1e-9;return n
def runs(b):  # b (n,9) bool -> number of separate True runs per row
    d=np.diff(np.c_[np.zeros(len(b),bool),b].astype(np.int8),axis=1);return (d==1).sum(1)
def do(s):
    o=f'{OD}{s}.npz'
    if os.path.exists(o):return
    t0=time.time();M=np.stack([tifffile.imread(f'{SM}{s}/{c}.tif') for c in 'xyz'],-1).astype(np.float32)[::2];ok=(M>0).all(-1);N=normals(M)
    ok&=((np.arange(ok.shape[0])//32)%4==0)[:,None];H,W=ok.shape
    r,c=np.nonzero(ok);P0=M[r,c];n=N[r,c];offs=np.arange(-4,5)
    Q=np.rint((P0[:,None,:]+offs[None,:,None]*4*n[:,None,:])/4.0).astype(np.int64)[...,[2,1,0]]  # (n,9,3) zyx L4
    Kc=Q//64;key=(Kc[...,0]*10**8+Kc[...,1]*10**4+Kc[...,2]).ravel();uk,inv=np.unique(key,return_inverse=True)
    vals=np.zeros((len(key),3),np.uint8);good=np.zeros(len(key),bool);qq=(Q%64).reshape(-1,3)
    order=np.argsort(inv,kind='stable');bounds=np.searchsorted(inv[order],np.arange(len(uk)+1))
    for u in range(len(uk)):
        k=(int(uk[u]//10**8),int(uk[u]//10**4%10**4),int(uk[u]%10**4));fn=f'{CD}{k[0]}_{k[1]}_{k[2]}.bin'
        if not os.path.exists(fn) or min(k)<0:continue
        a=np.frombuffer(vnc.Delta3D(quant=1,channel_axis='first').decode(open(fn,'rb').read()),np.uint8).reshape(6,64,64,64)
        ii=order[bounds[u]:bounds[u+1]];q=qq[ii];vals[ii]=a[[0,1,2]][:,q[:,0],q[:,1],q[:,2]].T;good[ii]=True
    vals=vals.reshape(len(r),9,3);good=good.reshape(len(r),9).all(1)
    p=vals[...,0].astype(np.float32);L=np.hypot((vals[...,1]-127.5)/127.5,(vals[...,2]-127.5)/127.5)
    Hh=np.where(L>=.9,p,0);Vv=np.where(L<.4,p,0);hb=Hh>=32;nr=runs(hb)
    feat={'H2':(nr>=2).astype(np.float32),'Hs':Hh.sum(1)/255,'Vs':Vv.sum(1)/255,'Hr':nr.astype(np.float32),
          'Hd':np.where(Hh.max(1)>=32,Hh.argmax(1)-4,np.nan).astype(np.float32)}
    out={k:np.full((H,W),np.nan,np.float32) for k in feat};okv=np.zeros((H,W),bool);okv[r[good],c[good]]=True
    for k,v in feat.items():out[k][r[good],c[good]]=v[good]
    np.savez_compressed(o,ok=okv,**out);print(time.strftime('%H:%M'),s,(H,W),'nodes',len(r),'valid',int(good.sum()),'chunks',len(uk),'s',round(time.time()-t0),flush=True)
if __name__=='__main__':
    for s in (sys.argv[1:] or SEG):do(s)
    print('DONE',flush=True)
