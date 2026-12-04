"""Arc-length frame for the Paris 4 spiral segments: per segment column (every 4th L5 px of the normalized mesh)
cumulative arc s (mm) and angle th around the umbilicus -> $KOL_DATA/k2m/arc_{seg}.npz.
Usage: python prep_arc.py <umbilicus.json> [scale=0.25]
  umbilicus: PHercParis4/representations/umbilicus/20260411134726-umbilicus-20260524235033.json (full-res voxels);
  the normalized meshes are in 4x-downsampled voxels, hence scale 0.25."""
import numpy as np,urllib.request,os,io,json,tifffile,sys,concurrent.futures as cf
D=os.environ.get('KOL_DATA','data');os.makedirs(f'{D}/k2m',exist_ok=True)
j=json.load(open(sys.argv[1]));P=j.get('control_points') or j.get('points') or j;P=np.array(sorted([(p['z'],p['y'],p['x']) for p in P]),float)*(float(sys.argv[2]) if len(sys.argv)>2 else .25);UZ,UY,UX=P.T
B='https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHercParis4/segments/%s/mesh/intermediate/tifxyz_normalized/%s.tif'
def g(u):
    for k in range(8):
        try:return urllib.request.urlopen(u,timeout=200).read()
        except Exception as e:print('retry',e,flush=True)
L=sorted(f[:-4] for f in os.listdir(f'{D}/k2') if f.endswith('.npy'))
def job(s):
    M=np.stack([tifffile.imread(io.BytesIO(g(B%(s,c)))).astype(np.float32) for c in 'xyz'],-1);M[~(M>0).all(-1)]=np.nan
    with np.errstate(all='ignore'):
        st=np.nanmedian(np.linalg.norm(np.diff(M,axis=1),axis=-1),0)*.0096;st=np.nan_to_num(st,nan=np.nanmedian(st))
        t=np.arctan2(M[...,1]-np.interp(M[...,2],UZ,UY),M[...,0]-np.interp(M[...,2],UZ,UX));a=np.arctan2(np.nanmean(np.sin(t),0),np.nanmean(np.cos(t),0))
    ok=np.isfinite(a);a=np.interp(np.arange(len(a)),np.flatnonzero(ok),np.unwrap(a[ok]))
    np.savez(f'{D}/k2m/arc_{s}.npz',s=np.r_[0,np.cumsum(st)],th=a);return s,len(a),round(float(st.sum())),round((a[-1]-a[0])/2/np.pi,2)
with cf.ThreadPoolExecutor(6) as ex:
    for r in ex.map(job,L):print(*r,flush=True)
