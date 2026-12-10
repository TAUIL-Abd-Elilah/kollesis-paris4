"""D1 embeddings (frozen teacher). Feature = [mean central 2^3 tokens, mean central 6^3 tokens, CLS], averaged over the crop and its z-flip.
Usage: embed.py DEVICE [max] -> d1/feats.npz (idx, F). Robust per-crop normalisation = vc_reader Normalize('robust') reference (1/99 % clip, median, 1.4826 MAD)."""
import sys,os,glob,time,numpy as np,torch
sys.path.insert(0,'D:/Kollesis/d1');from load import load,nv
def robust(x):
    v=x.astype(np.float64).ravel();lo,hi=np.percentile(v,[1,99]);x=np.clip(x,lo,hi).astype(np.float64)
    c=np.percentile(x,50);s=1.4826*np.percentile(np.abs(x-c),50)
    if not(np.isfinite(s) and s>=1e-6):s=x.std() if x.std()>=1e-6 else 1.0
    return ((x-c)/s).astype(np.float32)
@torch.no_grad()
def feat(bb,x,dev):
    t=torch.from_numpy(np.stack([x,x[::-1].copy()]))[:,None].to(dev)
    nv._configure_backbone_for_spatial_shape(bb,(128,128,128))
    o=bb.forward_features(t,masks=None,view_kind='global');P=o['x_norm_patchtokens'].float().reshape(2,16,16,16,-1);cls=o['x_norm_clstoken'].float()
    f=torch.cat([P[:,7:9,7:9,7:9].mean((1,2,3)),P[:,5:11,5:11,5:11].mean((1,2,3)),cls],1)
    return f.mean(0).cpu().numpy()
if __name__=='__main__':
    dev=sys.argv[1];mx=int(sys.argv[2]) if len(sys.argv)>2 else None
    if dev=='cuda':torch.cuda.set_per_process_memory_fraction(0.25)
    bb,_,_,_=load(dev);fs=sorted(glob.glob('D:/Kollesis/d1/crops/*.npy'),key=lambda f:int(os.path.basename(f)[:-4]))
    if mx:fs=fs[:mx]
    idx=[];F=[];t0=time.time()
    for n,f in enumerate(fs):
        idx.append(int(os.path.basename(f)[:-4]));F.append(feat(bb,robust(np.load(f)),dev))
        if n%50==0:print(n,len(fs),round(time.time()-t0),flush=True)
    out='D:/Kollesis/d1/feats.npz' if not mx else 'D:/Kollesis/d1/feats_test.npz'
    np.savez(out,idx=np.array(idx),F=np.array(F));print('DONE',len(idx),round(time.time()-t0),flush=True)
