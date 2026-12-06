"""Sheet-following cross-section: along-sheet (+-MM mm around an arc) x normal offset (+-OFF L2 vx), CT at L1, 3 heights.
sheetx.py arcs.json outdir [MM=25] [OFF=60]   arcs.json {name: arc}"""
import sys,os,glob,json,numpy as np,tifffile
sys.path.insert(0,'D:/Kollesis/tools');import vsamp
from PIL import Image
K='C:/VesuviusTemp/kol/';O=K+'k2/';SM='D:/Kollesis/data/smesh/';SEG=[os.path.basename(f)[:-4] for f in sorted(glob.glob(O+'*.npy'))][::-1]
U='https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr/1'
J=json.load(open(sys.argv[1]));od=sys.argv[2];MM=float(sys.argv[3]) if len(sys.argv)>3 else 25;OFF=int(sys.argv[4]) if len(sys.argv)>4 else 60
os.makedirs(od,exist_ok=True);F_={};off=0
for s in SEG:z=np.load(f'{K}k2m/arc_{s}.npz');F_[s]=(off,z['s']);off+=z['s'][-1]
for name,arc in J.items():
    for s in SEG:
        o,sa=F_[s]
        if o<=arc<o+sa[-1]:break
    M=np.stack([tifffile.imread(f'{SM}{s}/{k}.tif') for k in 'xyz'],-1).astype(np.float64)  # (rows, cols, 3) L2 vx
    sc=M.shape[1]/len(sa);c=float(np.interp(arc-o,sa,np.arange(len(sa))))*sc  # arc-frame index -> mesh col (approx scale)
    n=int(MM/0.192);panels=[]
    for fr in(.3,.5,.7):
        r=int(fr*(M.shape[0]-1));row=M[r];cs=np.arange(max(0,int(c)-n),min(M.shape[1]-1,int(c)+n))
        P=row[cs];ok=(P!=-1).all(1)&np.isfinite(P).all(1)&(np.abs(P).sum(1)>0)
        if ok.sum()<10:continue
        # dense resample along the sheet at 1 L2 vx
        d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P[ok],axis=0),axis=1))];t=np.arange(0,d[-1],1.0)
        Q=np.stack([np.interp(t,d,P[ok][:,k]) for k in range(3)],1)
        T=np.gradient(Q,axis=0);T[:,2]=0;T/=np.linalg.norm(T,axis=1,keepdims=True)+1e-9;N=np.stack([-T[:,1],T[:,0],np.zeros(len(T))],1)
        from scipy.ndimage import gaussian_filter1d
        N=gaussian_filter1d(N,25,axis=0);N/=np.linalg.norm(N,axis=1,keepdims=True)+1e-9
        offs=np.arange(-OFF,OFF+.5,.5);X=Q[None]+offs[:,None,None]*N[None]   # (no, nt, 3) xyz L2
        Z=(X[...,[2,1,0]]*2).reshape(-1,3).astype(np.float32);v=vsamp.sample(U,Z,threads=24)[0].reshape(len(offs),len(t))
        # mark arc centre column
        dc=np.interp(c,cs[ok],d) if ok.any() else 0;img=v.astype(np.float32);ci=int(round(dc))
        img=np.repeat(img,1,0);panels.append((img,ci))
    W=max(p[0].shape[1] for p in panels);rows=[]
    for img,ci in panels:
        g=np.zeros((img.shape[0],W),np.float32);g[:,:img.shape[1]]=img
        lo,hi=np.percentile(g[g>0],1),np.percentile(g[g>0],99.5);g=np.clip((g-lo)/(hi-lo)*255,0,255)
        g[:6,max(0,ci-2):ci+3]=255;g[-6:,max(0,ci-2):ci+3]=255;rows.append(g);rows.append(np.full((8,W),255))
    im=np.concatenate(rows).astype(np.uint8);Image.fromarray(im).save(f'{od}/{name}.png');print(name,s,'col',round(c),im.shape,flush=True)
