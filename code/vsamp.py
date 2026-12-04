"""Sample a remote (or cached) zarr-v2 level at points (nearest), chunk by chunk. Points in that level's voxels (zyx)."""
import urllib.request,urllib.error,time,json,os,numpy as np,concurrent.futures as cf
def open_(url):
    m=json.loads(urllib.request.urlopen(url+'/.zarray',timeout=60).read());return m
def get(url,k,m,tries=30):
    import numcodecs
    for a in range(tries):
        try:
            b=urllib.request.urlopen(f'{url}/{k[0]}/{k[1]}/{k[2]}',timeout=120).read()
            if m['compressor']:b=numcodecs.get_codec(m['compressor']).decode(b)
            return np.frombuffer(b,np.uint8).reshape(m['chunks'])
        except urllib.error.HTTPError as e:
            if e.code in(403,404):return None
        except Exception:pass
        time.sleep(min(60,.5*2**a))
    raise RuntimeError(f'chunk {k} failed')
def sample(url,Q,threads=24,log=None):
    """Q (N,3) float32 zyx in level voxels -> uint8 (N,), and returns number of missing chunks."""
    m=open_(url);C=np.array(m['chunks']);SH=np.array(m['shape']);g=np.rint(Q).astype(np.int32);ok=((g>=0)&(g<SH)).all(1)
    n=(SH+C-1)//C;cid=np.full(len(g),-1,np.int64);cc=g//C;cid=np.where(ok,(cc[:,0]*n[1]+cc[:,1]).astype(np.int64)*n[2]+cc[:,2],-1)
    o=np.argsort(cid,kind='stable');s=cid[o];st=np.searchsorted(s,0);u,i0=np.unique(s[st:],return_index=True);i0=np.r_[i0+st,len(s)]
    out=np.zeros(len(g),np.uint8);miss=0;t=time.time()
    def job(j):
        k=int(u[j]);k=(k//(n[1]*n[2]),k//n[2]%n[1],k%n[2]);a=get(url,k,m)
        if a is None:return 0
        I=o[i0[j]:i0[j+1]];r=g[I]-np.array(k)*C;out[I]=a[r[:,0],r[:,1],r[:,2]];return 1
    with cf.ThreadPoolExecutor(threads) as ex:
        for c,r in enumerate(ex.map(job,range(len(u)))):
            miss+=1-r
            if c%200==0:print('chunk',c,len(u),'missing',miss,round(time.time()-t),flush=True)
    return out,miss
