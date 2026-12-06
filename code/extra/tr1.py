"""Track-end test: long horizontal surface tracks; do their ends concentrate at the 7 GP joins? (exploratory known-answer)"""
import os,json,numpy as np
from scipy.spatial import cKDTree
T='D:/Kollesis/ext/tracks/';MINL=float(os.environ.get('MINL','300'))
f=np.fromfile(T+'family_codes.i8',np.int8);o=np.fromfile(T+'offsets.i64',np.int64);a=np.fromfile(T+'arclengths.f64');zb=np.fromfile(T+'z_bounds.i32',np.int32).reshape(-1,2)
C=np.memmap(T+'coordinates.i32',np.int32,'r').reshape(-1,3)
print('first track pts',C[o[0]:o[0]+3].tolist(),'zb',zb[0].tolist())
sel=np.where((f==0)&(a>=MINL))[0];print('h tracks >=',MINL,'vx:',len(sel))
s0=C[o[sel]].astype(np.float32);s1=C[o[sel+1]-1].astype(np.float32)
# axis order: the constant axis in h tracks equals z
ax=int(np.argmin([np.abs(s0[:,k]-s1[:,k]).mean() for k in range(3)]));print('z axis index',ax)
order=[k for k in range(3) if k!=ax];
def xyz(p):  # to mesh xyz (L2); guess remaining axes are (y,x) or (x,y): test both later
    return p
z=np.load('D:/Kollesis/k3d/mesh_nodes.npz');X,A=z['X'],z['A'];K=cKDTree(X)
best=None
for perm in([0,1,2],[2,1,0],[1,2,0],[2,0,1],[0,2,1],[1,0,2]):
    P=s0[:20000][:,perm];d,_=K.query(P);m=np.median(d)
    print('perm',perm,'median dist',round(float(m),1))
    if best is None or m<best[1]:best=(perm,m)
perm=best[0];E=np.concatenate([s0,s1])[:,perm];d,i=K.query(E);ar=A[i];ok=d<15
np.savez('D:/Kollesis/k3d/trk_ends.npz',arc=ar,d=d,E=E,tid=np.r_[sel,sel])
J=np.array([v['arc'] for v in json.load(open('D:/Kollesis/k3d/gp_arc.json')).values()])
g=ok&(ar>=10251)&(ar<11561);dj=(ar[g][:,None]-J[None]);k=np.argmin(abs(dj),1);sd=dj[np.arange(len(k)),k]
h,_=np.histogram(sd,bins=np.arange(-80,85,5));print('GP ends',g.sum());print('signed dist to nearest join, 5 mm bins -80..80:');print(h.tolist())
bg=np.median(h);print('bins within +-10 mm:',h[14:18].tolist(),'median bin',bg)
