"""Export join positions (arc mm in the spiral frame) as full-height 3D polylines in the VC3D same_windings.json format
(L2 voxel coordinates, one point per mesh row = 0.19 mm). Each join is one 'same wrap' collection: all its points lie on one winding.
Usage: export3d.py joins.json OUT.json   (joins.json: {"name": arc_mm, ...} or a list of arcs)"""
import sys,os,glob,json,numpy as np,tifffile
K=os.environ.get('KOL_DATA','data').rstrip('/')+'/';O=K+'k2/';SEG=[os.path.basename(f)[:-4] for f in sorted(glob.glob(O+'*.npy'))][::-1]
J=json.load(open(sys.argv[1]));J=J if isinstance(J,dict) else {f'k{round(a)}':a for a in J}
F_={};off=0
for s in SEG:z=np.load(f'{K}k2m/arc_{s}.npz');F_[s]=(off,z['s']);off+=z['s'][-1]
cols={};pid=0;cache={}
for n,(name,arc) in enumerate(J.items()):
    for s in SEG:
        o,sa=F_[s]
        if o<=arc<o+sa[-1]:
            c=int(np.argmin(abs(o+sa-arc)))
            if s not in cache:cache[s]=np.stack([tifffile.imread(f'{K}smesh/{s}/{k}.tif') for k in 'xyz'],-1)
            m=cache[s][:,c];ok=(m>0).all(-1);pts={}
            for r in np.nonzero(ok)[0]:pts[str(pid)]=dict(creation_time=0,p=[float(v) for v in m[r]],wind_a=None);pid+=1
            cols[str(n)]=dict(color=[1.0,0.3,0.1],metadata=dict(winding_is_absolute=False,source='kollesis-paris4',arc_mm=float(arc),segment=s,mesh_col=c),name=f'kollesis_{name}',points=pts)
            print(name,round(arc,1),s,'col',c,'points',len(pts));break
json.dump(dict(collections=cols,vc_pointcollections_json_version='1'),open(sys.argv[2],'w'))
