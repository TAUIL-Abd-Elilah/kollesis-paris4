import sys,json,time,numpy as np;sys.path.insert(0,'D:/Kollesis/tools');from surf2 import Vol,build,render,resample
URL={'0139':'https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0139/volumes/20260102150214-2.399um-0.2m-78keV-masked.zarr/2',
     '1451':'https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1451/volumes/20260319101107-2.399um-0.2m-78keV-masked.zarr/2'}
FD='C:/VesuviusTemp/kol/fib/'
def seed(e,half=1600):
    """fibre line points (L2) resampled at 1 vox in xy, with their own z (smoothed); centred on the tag"""
    from scipy.ndimage import gaussian_filter1d
    d=json.load(open(f"{FD}{e['scroll']}_fibers/{e['f']}"));L=np.array(d['line_points'])/4;p=np.array(e['pos'])/4
    s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(L[:,:2],axis=0),axis=1))];u=np.arange(0,s[-1],1.0)
    R=np.c_[np.interp(u,s,L[:,0]),np.interp(u,s,L[:,1])];Zr=gaussian_filter1d(np.interp(u,s,L[:,2]),20,mode='nearest')
    j=np.argmin(((R-p[:2])**2).sum(1)+(Zr-p[2])**2);a,b=max(0,j-half),min(len(R),j+half+1)
    return R[a:b],Zr[a:b],j-a,d.get('vc_open_data_source_path','')
def run(e,HZ=520,half=1600):
    row,z0,ci,src=seed(e,half);V=Vol(URL[e['scroll']]);G,Z=build(V,row,z0,HZ);S=render(V,G,Z)
    return S,G,Z,ci,z0,V.nbytes,src
if __name__=='__main__':
    E=json.load(open('D:/Kollesis/data/ends3.json'));idx=int(sys.argv[1]);e=E[idx];t0=time.time()
    S,G,Z,ci,z0,nb,src=run(e,int(sys.argv[2]),int(sys.argv[3]));print(e['kind'],S.shape,'ci',ci,'z0',np.median(z0),'tagz',e['pos'][2]/4,'s',round(time.time()-t0),'MB',nb>>20)
    np.savez_compressed(f'D:/Kollesis/x2/proto_{idx}.npz',S=S,G=G,Z=Z,ci=ci)
