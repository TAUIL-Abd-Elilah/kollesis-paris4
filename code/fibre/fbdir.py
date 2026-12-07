"""Descriptive (no gate): what do fibre channels nx,ny / sheet_nx,sheet_ny mean? Compare with the annotated H fibre's own tangent and the
in-plane row normal on X2 middle rows (1451, newest model). Prints |cos| distributions."""
import sys,os,glob,json,numpy as np,urllib.request,concurrent.futures as cf
sys.path.insert(0,'D:/Kollesis/pylib');sys.path.insert(0,'D:/Kollesis/tools');from vc_delta3d import numcodecs as vnc;from surf2 import normals
from scipy.ndimage import gaussian_filter1d
U='https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1451/representations/predictions/fibers/20260319101107-fibers-20261018133330-L1/PHerc1451-20260319101107-las-sd1-a4663de6.zarr/sd2/4/0/'
C={}
def fetch(k):
    try:return k,np.frombuffer(vnc.Delta3D(quant=1,channel_axis='first').decode(urllib.request.urlopen(U+'/'.join(map(str,k)),timeout=120).read()),np.uint8).reshape(6,64,64,64)
    except Exception:return k,None
def samp(P):
    q=np.rint(P).astype(np.int64);kk=q//64;keys=[tuple(int(v) for v in x) for x in np.unique(kk,axis=0)];need=[k for k in keys if k not in C]
    with cf.ThreadPoolExecutor(16) as ex:
        for k,a in ex.map(fetch,need):C[k]=a
    out=np.zeros((len(q),6),np.float32);r=q%64
    for k in keys:
        a=C[k]
        if a is None:continue
        m=(kk==np.array(k)).all(1);rr=r[m];out[m]=a[:,rr[:,0],rr[:,1],rr[:,2]].T
    return out
dec=lambda v:(v-128)/127.
I=[os.path.basename(f)[:-4] for f in sorted(glob.glob('D:/Kollesis/x2/s/*.npz')) if str(np.load(f)['scroll'])=='1451'][:int(sys.argv[1]) if len(sys.argv)>1 else 5]
CF,CS,CFN=[],[],[]
for i in I:
    d=np.load(f'D:/Kollesis/x2/s/{i}.npz');G=d['G'].astype(np.float32);Z=d['Z'].astype(np.float32);r=G.shape[0]//2;g=G[r][::4];z=Z[r][::4]
    T=np.gradient(gaussian_filter1d(g,4,axis=0),axis=0);T/=np.linalg.norm(T,axis=1,keepdims=True)+1e-9;N=normals(G[r])[::4]
    V=np.stack([samp(np.c_[z,(g+o*4*N)[:,1],(g+o*4*N)[:,0]]/4.0) for o in range(-4,5)],1)  # (n,9,6)
    j=V[:,:,0].argmax(1);v=V[np.arange(len(j)),j];ok=v[:,0]>=32
    f=np.c_[dec(v[:,1]),dec(v[:,2])];s=np.c_[dec(v[:,4]),dec(v[:,5])]
    cf_=abs((f*T).sum(1))/(np.linalg.norm(f,axis=1)+1e-9);cs_=abs((s*N).sum(1))/(np.linalg.norm(s,axis=1)+1e-9);cfn=abs((f*N).sum(1))/(np.linalg.norm(f,axis=1)+1e-9)
    CF+=list(cf_[ok]);CS+=list(cs_[ok]);CFN+=list(cfn[ok]);print(i,'fibre pts',ok.sum(),'of',len(ok),flush=True)
for nm,x in(('|cos(fibre dir, H-fibre tangent)|',CF),('|cos(fibre dir, row normal)|',CFN),('|cos(sheet n, row normal)|',CS)):
    print(nm,'pct 10/25/50/75/90',np.percentile(x,[10,25,50,75,90]).round(2),'n',len(x))
