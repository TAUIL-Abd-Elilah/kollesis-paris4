"""TH1 (pre-registered): double-layer thickness on L3 surface volumes of the GP spiral segments. -> k3d/th1/<seg>.npz"""
import sys,os,json,time,numpy as np,urllib.request,concurrent.futures as cf
from scipy.ndimage import gaussian_filter1d
B='https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHercParis4/segments/%s/surface-volumes/2.4um-0.22m-78keV-volume-20260411134726.zarr/3'
OD='D:/Kollesis/k3d/th1/';os.makedirs(OD,exist_ok=True);NT=int(os.environ.get('NT','8'))
def get(u):
    for t in range(8):
        try:
            with urllib.request.urlopen(u,timeout=120) as r:return r.read()
        except urllib.error.HTTPError as e:
            if e.code in(403,404):return None
        except Exception:time.sleep(2+2*t)
    raise RuntimeError(u)
def otsu(x):
    h,e=np.histogram(x,bins=256,range=(0,256));p=h/h.sum();w=np.cumsum(p);mu=np.cumsum(p*np.arange(256));mt=mu[-1]
    s=(mt*w-mu)**2/(w*(1-w)+1e-12);return float(np.argmax(s))
def chunk_feats(a):
    p=gaussian_filter1d(a.astype(np.float32),2,axis=0);D=p.shape[0];P=p.reshape(D,-1);valid=P.max(0)>8
    if valid.sum()<100:return None
    tau=otsu(P[:,valid].ravel());b=P>tau;idx=np.arange(D)[:,None];c=D//2
    up=np.where(b&(idx>=c),idx,10**4).min(0);dn=np.where(b&(idx<=c),idx,-10**4).max(0)
    anc=np.where(b[c],c,np.where((up-c)<=(c-dn),up,dn));ok=valid&(abs(anc-c)<=12)
    F=~b;end=np.where(F&(idx>anc[None]),idx,D).min(0)-1;st=np.where(F&(idx<anc[None]),idx,-1).max(0)+1
    T=(end-st+1)*2.4;run=(idx>=st[None])&(idx<=end[None]);M=((P-tau)*run).sum(0);Bm=(P*run).sum(0)/np.maximum(run.sum(0),1)
    out=np.stack([T,M,Bm]).astype(np.float32);out[:,~ok]=np.nan;return out.reshape(3,128,128)
for s in sys.argv[1:]:
    o=f'{OD}{s}.npz'
    if os.path.exists(o):continue
    z=json.loads(get(B%s+'/.zarray'));D,H,W=z['shape'];sep=z.get('dimension_separator','.');nr,nc=(H+127)//128,(W+127)//128;rows=list(range(4,nr,24))
    R=np.full((3,len(rows),W),np.nan,np.float32);t0=time.time()
    def job(rq):
        ri,q=rq;b=get(B%s+'/'+sep.join(['0',str(rows[ri]),str(q)]))
        if b is None:return ri,q,None
        a=np.frombuffer(b,np.uint8).reshape(D,128,128);f=chunk_feats(a)
        return ri,q,None if f is None else np.nanmedian(f,1)
    with cf.ThreadPoolExecutor(NT) as ex:
        for k,(ri,q,m) in enumerate(ex.map(job,[(ri,q) for ri in range(len(rows)) for q in range(nc)])):
            if m is not None:w=min(128,W-q*128);R[:,ri,q*128:q*128+w]=m[:,:w]
            if k%200==0:print(time.strftime('%H:%M'),s,k,'/',len(rows)*nc,flush=True)
    np.savez(o,R=R,W=W,H=H,rows=rows);print(time.strftime('%H:%M'),s,'done',round(time.time()-t0),'s',flush=True)
