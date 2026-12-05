"""3D radial neighbours on the 28 Paris 4 spiral meshes (tifxyz_normalized, L2 voxels, 0.192 mm/node).
Per z level (every ZS vx), all mesh nodes within +-60 vx of the level form a KD tree. For query nodes near the level
(every QC columns) the normal line is intersected with other windings (arc > 30 mm away): per winding cluster the node
closest to the line (t < 12 vx) gives the signed distance d. Up to 3 windings each side, nearest first.
Usage: radial.py OUT.npz [QC=5] [ZS=520]"""
import sys,os,glob,numpy as np,tifffile;from scipy.spatial import cKDTree
K=os.environ.get('KOL_DATA','data').rstrip('/')+'/';O=K+'k2/';SEG=[os.path.basename(f)[:-4] for f in sorted(glob.glob(O+'*.npy'))][::-1]
out=sys.argv[1];QC=int(sys.argv[2]) if len(sys.argv)>2 else 5;ZS=int(sys.argv[3]) if len(sys.argv)>3 else 520
F_={};off=0;ALL=[]
for si,s in enumerate(SEG):
    z=np.load(f'{K}k2m/arc_{s}.npz');F_[s]=(off,z['s']);o=off;off+=z['s'][-1]
    m=np.stack([tifffile.imread(f'{K}smesh/{s}/{c}.tif') for c in 'xyz'],-1);ok=(m>0).all(-1)
    nrm=np.cross(np.roll(m,-2,1)-np.roll(m,2,1),np.roll(m,-2,0)-np.roll(m,2,0));nrm/=np.linalg.norm(nrm,axis=-1,keepdims=True)+1e-9
    okn=ok&np.roll(ok,-2,1)&np.roll(ok,2,1)&np.roll(ok,-2,0)&np.roll(ok,2,0);okn[:2]=okn[-2:]=False;okn[:,:2]=okn[:,-2:]=False
    r,c=np.nonzero(ok);ALL.append((np.full(len(r),si,np.int16),r.astype(np.int16),c.astype(np.int16),m[r,c],(o+z['s'][c]).astype(np.float32),nrm[r,c].astype(np.float32),okn[r,c]))
    print(s,len(r),flush=True)
SI,R,C,P,AR,N,OKN=[np.concatenate(x) for x in zip(*ALL)];del ALL
zl=np.arange(3000+ZS//2,18000,ZS);res=[]
for Z in zl:
    w=np.nonzero(abs(P[:,2]-Z)<60)[0]
    if len(w)<100:continue
    T=cKDTree(P[w]);q=w[(abs(P[w,2]-Z)<10)&OKN[w]&(C[w]%QC==0)&(AR[w]>=float(os.environ.get('ARCLO',-1)))&(AR[w]<float(os.environ.get('ARCHI',1e9)))]
    idx=T.query_ball_point(P[q],100,workers=14)
    for i,ii in zip(q,idx):
        ii=w[np.asarray(ii)];a=AR[ii];far=abs(a-AR[i])>30
        if not far.any():continue
        ii,a=ii[far],a[far];v=P[ii]-P[i];d=v@N[i];t=np.linalg.norm(v-np.outer(d,N[i]),axis=1);k=t<12
        if not k.any():continue
        ii,a,d,t=ii[k],a[k],d[k],t[k];oa=np.argsort(a);cl=np.concatenate([[0],np.cumsum(np.diff(a[oa])>30)]);cid=np.empty(len(a),int);cid[oa]=cl
        hits=[]
        for c_ in np.unique(cid):
            kk=np.nonzero(cid==c_)[0];j=kk[np.argmin(t[kk])];hits.append((d[j],a[j]))
        row=[SI[i],R[i],C[i],AR[i]]
        for side in(1,-1):
            hs=sorted([h for h in hits if np.sign(h[0])==side],key=lambda h:abs(h[0]))[:3];hs+= [(np.nan,np.nan)]*(3-len(hs))
            row+= [h[1] for h in hs]+[h[0] for h in hs]
        res.append(row)
    print('z',Z,'queries',len(q),'rows so far',len(res),flush=True)
res=np.array(res,np.float32);np.save(out,res)
cols='si r c arc out1 out2 out3 dout1 dout2 dout3 in1 in2 in3 din1 din2 din3'.split()
for lo in range(0,12000,1500):
    k=(res[:,3]>=lo)&(res[:,3]<lo+1500)
    if k.any():print(lo,'n',k.sum(),'found out1',round(np.isfinite(res[k,4]).mean(),2),'dArc out1',np.nanmedian(res[k,4]-res[k,3]),'in1',np.nanmedian(res[k,10]-res[k,3]),'gap',np.nanmedian(res[k,7]),np.nanmedian(res[k,13]))
print('DONE')
