"""Map the 7 GP banner arrows (raw, no offsets) to the spiral arc frame via 3D: GP mesh column -> L2 xyz -> nearest spiral node."""
import os,glob,json,numpy as np,tifffile;from scipy.spatial import cKDTree
A=dict([('20230929220926',.583),('20231005123336',.485),('20231007101619',.369),('20231210121321',.207),('20231012184424',.676),('20231022170901',.525),('20230702185753',.59)])
K=os.environ.get('KOL_DATA','data').rstrip('/')+'/';O=K+'k2/';SEG=[os.path.basename(f)[:-4] for f in sorted(glob.glob(O+'*.npy'))][::-1]
F_={};off=0;P=[];AR=[]
for s in SEG:
    z=np.load(f'{K}k2m/arc_{s}.npz');o=off;F_[s]=(off,z['s']);off+=z['s'][-1]
    if o+z['s'][-1]<9500:continue
    m=np.stack([tifffile.imread(f'{K}smesh/{s}/{c}.tif') for c in 'xyz'],-1);ok=(m>0).all(-1);r,c=np.nonzero(ok);P.append(m[r,c]);AR.append(o+z['s'][c])
P=np.concatenate(P);AR=np.concatenate(AR);T=cKDTree(P);out={}
for s,f in A.items():
    M=np.stack([tifffile.imread(f'{K}gp/mesh/{s}/{c}.tif').astype(np.float32) for c in 'xyz'],-1);ok=(M>0).all(-1);W=M.shape[1]
    res=[]
    for df in(-0.02,0,0.02):
        c=int((f+df)*W);q=M[ok[:,c],c][::5]/4;d,i=T.query(q,distance_upper_bound=8);g=np.isfinite(d)
        res.append((float(np.median(AR[i[g]])) if g.any() else None,float(g.mean())))
    # mm per GP column near the arrow: from the 3D arc of +-2 % of width
    out[s]=dict(arc=res[1][0],assigned=res[1][1],arc_m2=res[0][0],arc_p2=res[2][0],width_mm=None)
    print(s,f,out[s],flush=True)
json.dump(out,open(K+'gp_arc.json','w'),indent=1)
