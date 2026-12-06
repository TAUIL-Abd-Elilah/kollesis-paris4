"""P16: face cue F0 at L3 on spiral segments, every 8th chunk row. Usage: p16.py SEG [SEG...]  -> k3d/l3/{seg}.npz"""
import sys,os,json,numpy as np,urllib.request,concurrent.futures as cf
B='https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHercParis4/segments/%s/surface-volumes/2.4um-0.22m-78keV-volume-20260411134726.zarr/3'
os.makedirs('D:/Kollesis/k3d/l3',exist_ok=True)
def get(u,n=4):
    for t in range(n):
        try:
            with urllib.request.urlopen(u,timeout=60) as r:return r.read()
        except urllib.error.HTTPError as e:
            if e.code in(403,404):return None
        except Exception:pass
    raise RuntimeError(u)
for s in sys.argv[1:]:
    out=f'D:/Kollesis/k3d/l3/{s}.npz'
    if os.path.exists(out):continue
    z=json.loads(get(B%s+'/.zarray'));D,H,W=z['shape'];c=z['chunks'];sep=z.get('dimension_separator','.')
    nr,nc=(H+127)//128,(W+127)//128;rows=list(range(0,nr,8));FB=np.full((len(rows),W),np.nan,np.float32);NB=np.zeros((len(rows),W),np.int32)
    def job(rq):
        ri,q=rq;r=rows[ri];b=get(B%s+'/'+sep.join(['0',str(r),str(q)]))
        if b is None:return ri,q,None,None
        a=np.frombuffer(b,np.uint8).reshape(D,128,128).astype(np.float32)
        v=a[48:60].mean(0)>8;f=a[0:36].mean(0)-a[36:72].mean(0);n=v.sum(0);m=(f*v).sum(0)/np.maximum(n,1)
        return ri,q,m,n
    with cf.ThreadPoolExecutor(32) as ex:
        for k,(ri,q,m,n) in enumerate(ex.map(job,[(ri,q) for ri in range(len(rows)) for q in range(nc)])):
            if m is None:continue
            w=min(128,W-q*128);FB[ri,q*128:q*128+w]=m[:w];NB[ri,q*128:q*128+w]=n[:w]
            if k%300==0:print(s,k,'/',len(rows)*nc,flush=True)
    FB[NB<20]=np.nan;np.savez(out,F=FB,N=NB,W=W,H=H);print(s,'done',W,H,flush=True)
