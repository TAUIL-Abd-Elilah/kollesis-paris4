"""FB1 (pre-registered in NOTES): sample the Paris 4 fibre prediction (L4) along spiral-mesh normals; per-node features -> k3d/fb1/<seg>.npz."""
import sys,os,glob,json,time,numpy as np,tifffile,urllib.request,concurrent.futures as cf
sys.path.insert(0,'D:/Kollesis/pylib');from vc_delta3d import numcodecs as vnc
K='C:/VesuviusTemp/kol/';SM='D:/Kollesis/data/smesh/';OD='D:/Kollesis/k3d/fb1/';os.makedirs(OD,exist_ok=True)
URL='https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHercParis4/representations/predictions/fibers/20260411134726-fibers-20261018133330-L1/PHercParis4-20260411134726-las-sd1-6e637e83.zarr/sd2/4/0/'
SH=np.array([4737,2044,2044]);COD=vnc.Delta3D(quant=1,channel_axis='first');CACHE={};ORDER=[]
FAILS=[];CDIR='C:/VesuviusTemp/kol/fibc/';os.makedirs(CDIR,exist_ok=True)  # raw-chunk disk cache (added 6 Dec 22:55; results unchanged)
def fetch(k):
    err='';fn=f'{CDIR}{k[0]}_{k[1]}_{k[2]}'
    if os.path.exists(fn+'.404'):return k,None
    if os.path.exists(fn+'.bin'):
        b=open(fn+'.bin','rb').read();a=np.frombuffer(vnc.Delta3D(quant=1,channel_axis='first').decode(b),np.uint8).reshape(6,64,64,64);return k,a[[0,3]].copy()
    for t in range(8):
        try:
            b=urllib.request.urlopen(f'{URL}{k[0]}/{k[1]}/{k[2]}',timeout=120).read()
            open(fn+'.tmp','wb').write(b);os.replace(fn+'.tmp',fn+'.bin')
            a=np.frombuffer(vnc.Delta3D(quant=1,channel_axis='first').decode(b),np.uint8).reshape(6,64,64,64);return k,a[[0,3]].copy()
        except urllib.error.HTTPError as e:
            if e.code in(403,404):open(fn+'.404','w').close();return k,None
            err=repr(e)
        except Exception as e:err=repr(e);time.sleep(2+2*t)
    FAILS.append((k,err[:120]));return k,None
def get(keys):
    need=[k for k in keys if k not in CACHE]
    with cf.ThreadPoolExecutor(16) as ex:
        for k,a in ex.map(fetch,need):
            CACHE[k]=a;ORDER.append(k)
    while len(ORDER)>2500:CACHE.pop(ORDER.pop(0),None)
def sample(P):  # P (n,3) zyx L4 float -> presence, width (nearest)
    q=np.rint(P).astype(np.int64);ok=((q>=0)&(q<SH)).all(1);pr=np.zeros(len(q),np.uint8);wd=np.zeros(len(q),np.uint8)
    qk=q[ok]//64;keys=[tuple(x) for x in np.unique(qk,axis=0)];get(keys)
    idx=np.flatnonzero(ok);r=q[ok]%64;kk=qk[:,0]*10**8+qk[:,1]*10**4+qk[:,2]
    for u in np.unique(kk):
        m=kk==u;k=(int(u//10**8),int(u//10**4%10**4),int(u%10**4));a=CACHE.get(k)
        if a is None:continue
        rr=r[m];pr[idx[m]]=a[0][rr[:,0],rr[:,1],rr[:,2]];wd[idx[m]]=a[1][rr[:,0],rr[:,1],rr[:,2]]
    return pr,wd
def normals(M):
    dr=np.gradient(M,axis=0);dc=np.gradient(M,axis=1);n=np.cross(dr,dc);n/=np.linalg.norm(n,axis=-1,keepdims=True)+1e-9;return n
SEG=[os.path.basename(f)[:-4] for f in sorted(glob.glob(K+'k2/*.npy'))][::-1]
if __name__=='__main__':
    only=sys.argv[1:] or SEG
    for s in only:
        o=f'{OD}{s}.npz'
        if os.path.exists(o):continue
        t0=time.time();M=np.stack([tifffile.imread(f'{SM}{s}/{c}.tif') for c in 'xyz'],-1).astype(np.float32)[::2];ok=(M>0).all(-1);N=normals(M)
        ok&=((np.arange(ok.shape[0])//32)%4==0)[:,None]  # amendment: 25 % of rows in bands
        H,W=ok.shape;Ps=np.full((H,W),np.nan,np.float32);Pm=Ps.copy();Wd=Ps.copy()
        for r0 in range(0,H,32):
            if (r0//32)%4:continue
            sl=slice(r0,min(H,r0+64));m=ok[sl];P0=M[sl][m];n=N[sl][m];PR=[];WD=[]
            for off in range(-4,5):
                P=(P0+off*4*n)/4.0;pr,wd=sample(P[:,[2,1,0]]);PR.append(pr);WD.append(wd)
            PR=np.stack(PR,1).astype(np.float32);WD=np.stack(WD,1).astype(np.float32);ps=PR.sum(1)/255;pm=PR.max(1)
            ww=np.where(PR>=32,WD,np.nan);wd=np.nanmedian(ww,1)
            a=Ps[sl];a[m]=ps;b=Pm[sl];b[m]=pm;c=Wd[sl];c[m]=wd
        np.savez_compressed(o,Ps=Ps,Pm=Pm,Wd=Wd,ok=ok);print(time.strftime('%H:%M'),s,(H,W),'s',round(time.time()-t0),'cache',len(CACHE),'fails',len(FAILS),FAILS[-1:] if FAILS else '',flush=True)
    print('DONE',flush=True)
