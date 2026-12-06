"""Own surface around a fibre point. Row at z0 = the annotated H fibre (L2), propagated in z by ridge snapping
with arc-length resampling and smoothing (no loops). Output (9,H,W) float at 76.8 um, 9 slabs of 3 L2 vox (+-13 vox)."""
SMT,CLIP,CS,NS=10,1.0,2.0,3.0
import numpy as np,urllib.request,concurrent.futures as cf,json
from scipy.ndimage import gaussian_filter1d,median_filter
class Vol:
    def __init__(s,url):
        s.url=url;m=json.loads(urllib.request.urlopen(url+'/.zarray',timeout=60).read());s.sh=np.array(m['shape'])
        s.g=(s.sh+127)//128;s.slot=np.full(tuple(s.g),-1,np.int32);s.A=[np.zeros((128,128,128),np.uint8)];s.nbytes=0  # slot 0 = zeros
        s.slot[:]=-1
    def _get(s,k):
        for t in range(6):
            try:
                with urllib.request.urlopen(f'{s.url}/{k[0]}/{k[1]}/{k[2]}',timeout=90) as r:return np.frombuffer(r.read(),np.uint8).reshape(128,128,128)
            except urllib.error.HTTPError as e:
                if e.code in(403,404):return None
            except Exception:pass
        return None
    def nn(s,P):
        P=np.rint(P).astype(np.int64);P=np.clip(P,0,s.sh-1);K=P>>7;sl=s.slot[K[:,0],K[:,1],K[:,2]]
        if (sl<0).any():
            new=np.unique(K[sl<0],axis=0);keys=[tuple(k) for k in new]
            with cf.ThreadPoolExecutor(32) as ex:res=list(ex.map(s._get,keys))
            for k,a in zip(keys,res):
                if a is None:s.slot[k]=0
                else:s.slot[k]=len(s.A);s.A.append(a);s.nbytes+=a.nbytes
            sl=s.slot[K[:,0],K[:,1],K[:,2]]
        R=P&127;out=np.empty(len(P),np.float32)
        # group by slot without python loop over points
        A=s.A
        for u in np.unique(sl):
            m=sl==u;r=R[m];out[m]=A[u][r[:,0],r[:,1],r[:,2]]
        return out
    def tri(s,P):
        P=np.asarray(P,np.float64);f=np.floor(P);w=(P-f).astype(np.float32);f=f.astype(np.int64);v=0
        for dz in(0,1):
            for dy in(0,1):
                for dx in(0,1):
                    ww=(w[:,0] if dz else 1-w[:,0])*(w[:,1] if dy else 1-w[:,1])*(w[:,2] if dx else 1-w[:,2]);v=v+ww*s.nn(f+np.array([dz,dy,dx]))
        return v
    def free(s,zmin,zmax):  # drop chunks outside z range
        for k in zip(*np.nonzero(s.slot>0)):
            if k[0]*128+128<zmin or k[0]*128>zmax:s.A[s.slot[k]]=None;s.slot[k]=-1
def resample(c,n=None,step=1.0):
    d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(c,axis=0),axis=1))]
    if n is None:n=int(d[-1]/step)+1
    u=np.linspace(0,d[-1],n);return np.c_[np.interp(u,d,c[:,0]),np.interp(u,d,c[:,1])]
def normals(c):
    T=np.gradient(gaussian_filter1d(c,8,axis=0,mode='nearest'),axis=0);T/=np.linalg.norm(T,axis=1,keepdims=True)+1e-9;return np.c_[-T[:,1],T[:,0]]
def snap(V,z,c,rng=4):  # z scalar or per-point array
    N=normals(c);ts=np.arange(-rng-4,rng+4.5,0.5);n=len(c)
    q=c[:,None,:]+ts[None,:,None]*N[:,None,:];P=np.c_[np.repeat(np.broadcast_to(np.asarray(z,float),(n,)),len(ts)),q[...,1].ravel(),q[...,0].ravel()]
    pr=V.tri(P).reshape(n,len(ts));pr=gaussian_filter1d(gaussian_filter1d(pr,NS,axis=1),SMT,axis=0,mode='nearest')[:,8:-8];tt=ts[8:-8]
    off=tt[np.argmax(pr,1)];off=median_filter(off,61,mode='nearest');off=np.clip(gaussian_filter1d(off,20,mode='nearest'),-CLIP,CLIP)
    c=c+off[:,None]*N;c=gaussian_filter1d(c,CS,axis=0,mode='nearest');return resample(c,n=n)
def build(V,row0,z0,HZ=520,dz=1):
    """row0 (n,2) xy; z0 scalar or per-point (the fibre's own z). Row k of the surface = z0 + k. G every 4 slices; Z (H,n)"""
    z0=np.broadcast_to(np.asarray(z0,float),(len(row0),)).copy();c0=snap(V,z0,row0);rows={0:c0}
    for sgn in(1,-1):
        c=c0.copy()
        for k in range(dz,HZ+1,dz):
            c=snap(V,z0+sgn*k,c)
            if k%4==0:rows[sgn*k]=c.copy()
    ks=sorted(rows);return np.stack([rows[k] for k in ks]),z0[None,:]+np.array(ks)[:,None]
def render(V,G,Z):
    G2=G[:,::2];Z2=Z[:,::2];H,W=G2.shape[:2];N=np.stack([normals(G2[i]) for i in range(H)]);S=np.zeros((9,H,W),np.float32)
    for j,d in enumerate(range(-13,14)):
        q=G2+d*N;P=np.c_[Z2.ravel(),q[...,1].ravel(),q[...,0].ravel()];S[j//3]+=V.tri(P).reshape(H,W)/3
    H2,W2=H//2,W//4;return S[:,:H2*2,:W2*4].reshape(9,H2,2,W2,4).mean((2,4))
