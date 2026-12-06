"""Map eval-fibre trace endpoints (H fibres) to the spiral arc frame; test enrichment at GP joins."""
import sys,os,glob,json,numpy as np,tifffile
from scipy.spatial import cKDTree
K='C:/VesuviusTemp/kol/';SM='D:/Kollesis/data/smesh/';SEG=[os.path.basename(f)[:-4] for f in sorted(glob.glob(K+'k2/*.npy'))][::-1]
out='D:/Kollesis/k3d/mesh_nodes.npz'
if not os.path.exists(out):
    off=0;XS,AS=[],[]
    for s in SEG:
        sa=np.load(f'{K}k2m/arc_{s}.npz')['s'];M=np.stack([tifffile.imread(f'{SM}{s}/{k}.tif') for k in 'xyz'],-1)[::3,::2]
        sc=M.shape[1]*2/len(sa);cols=np.arange(0,M.shape[1]*2,2);ar=off+np.interp(cols/sc,np.arange(len(sa)),sa)
        A=np.broadcast_to(ar[None],M.shape[:2]);ok=(M>0).all(-1)&np.isfinite(M).all(-1);XS.append(M[ok].astype(np.float32));AS.append(A[ok].astype(np.float32));off+=sa[-1];print(s,ok.sum(),flush=True)
    np.savez(out,X=np.concatenate(XS),A=np.concatenate(AS))
z=np.load(out);X,A=z['X'],z['A'];T=cKDTree(X);print('nodes',len(X))
E=[];
for f in glob.glob('D:/Kollesis/ext/spiral1019/eval_fibers/*.json'):
    d=json.load(open(f));h=d['hv_classification'];tag=h.get('manual_tag') or h.get('automatic_tag');L=np.array(d['line_points'],float)
    if L.ndim!=2 or len(L)<2:continue
    L=L[:,:3] if L.shape[1]>=3 else L
    for p,end in((L[0],0),(L[-1],1)):E.append((tag,*(p/4),end,os.path.basename(f)))
P=np.array([e[1:4] for e in E],np.float32);dist,idx=T.query(P);arc=A[idx]
json.dump([dict(tag=e[0],arc=float(a),dist=float(dd),f=e[5]) for e,a,dd in zip(E,arc,dist)],open('D:/Kollesis/k3d/fib_ends.json','w'))
tags=np.array([e[0] for e in E]);print('endpoints',len(E),'H',(tags=='H').sum(),'dist median',np.median(dist).round(1),'<20vx',(dist<20).mean().round(2))
J=np.array([v['arc'] for v in json.load(open('D:/Kollesis/k3d/gp_arc.json')).values()])
for t in('H','V'):
    m=(tags==t)&(dist<20);a=arc[m];g=a[(a>=10251)&(a<11561)];print(t,'mapped',m.sum(),'in GP',len(g))
    if len(g):
        dj=np.min(abs(g[:,None]-J[None]),1);print(' frac within 10 mm of a join',np.mean(dj<=10).round(3),'expected uniform',round(7*20/1310,3),' within 20',np.mean(dj<=20).round(3),'exp',round(7*40/1310,3))
    h,_=np.histogram(a,bins=np.arange(0,11700,500));print(' arc histogram /500mm',h.tolist())
