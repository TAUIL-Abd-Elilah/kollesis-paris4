"""HF5 sampler (pre-registered in NOTES 'HF5 pre-registration', 7 Dec 00:25): H-over-H layering at the 7 GP joins vs 7 controls
(join + 80 mm), Paris 4 fibre model 20261018133330 at its native 9.6 um level (sd2/2). Raw chunks cached on C:/VesuviusTemp/kol/fibc5/.
Writes k3d/hf5_raw.json (per centre: arc offset per point, H2, S)."""
import sys,os,glob,json,time,numpy as np,tifffile,urllib.request,concurrent.futures as cf
sys.path.insert(0,'D:/Kollesis/pylib');sys.path.insert(0,'D:/Kollesis/tools');from vc_delta3d import numcodecs as vnc
from hf4 import clean,runs,stack
U='https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHercParis4/representations/predictions/fibers/20260411134726-fibers-20261018133330-L1/PHercParis4-20260411134726-las-sd1-6e637e83.zarr/sd2/2/'
K='C:/VesuviusTemp/kol/';SM='D:/Kollesis/data/smesh/';CD='C:/VesuviusTemp/kol/fibc5/';os.makedirs(CD,exist_ok=True)
CS=np.array([64,64,64]);CACHE={};FAILS=[];DEC=vnc.Delta3D(quant=1,channel_axis='first');SH=np.array([18946,8174,8174])
def raw(key,fn):
    if os.path.exists(fn+'.404'):return None
    if os.path.exists(fn+'.bin'):return open(fn+'.bin','rb').read()
    err=''
    for t in range(8):
        try:
            b=urllib.request.urlopen(U+'0/'+key,timeout=120).read();open(fn+'.tmp','wb').write(b);os.replace(fn+'.tmp',fn+'.bin');return b
        except urllib.error.HTTPError as e:
            if e.code in(403,404):open(fn+'.404','w').close();return None
            err=repr(e)
        except Exception as e:err=repr(e);time.sleep(2+2*t)
    FAILS.append((key,err[:100]));return 'FAIL'
def fetch(k):
    b=raw('/'.join(map(str,k)),CD+'%d_%d_%d'%k)
    if b is None or b=='FAIL':return k,None
    return k,np.frombuffer(DEC.decode(b),np.uint8).reshape(6,64,64,64)[:3].copy()
def sample(P):
    q=np.rint(P).astype(np.int64);ok=((q>=0)&(q<SH)).all(1);out=np.zeros((len(q),3),np.uint8);good=np.zeros(len(q),bool)
    qk=q//CS;keys=[tuple(int(v) for v in x) for x in np.unique(qk[ok],axis=0)];need=[k for k in keys if k not in CACHE]
    with cf.ThreadPoolExecutor(16) as ex:
        for k,a in ex.map(fetch,need):CACHE[k]=a
    idx=np.flatnonzero(ok);r=q[ok]%CS;kk=qk[ok]
    for k in keys:
        a=CACHE[k]
        if a is None:continue
        m=(kk==np.array(k)).all(1);rr=r[m];out[idx[m]]=a[:,rr[:,0],rr[:,1],rr[:,2]].T;good[idx[m]]=True
    if len(CACHE)>400:CACHE.clear()
    return out,good
def normals(M):
    dr=np.gradient(M,axis=0);dc=np.gradient(M,axis=1);n=np.cross(dr,dc);n/=np.linalg.norm(n,axis=-1,keepdims=True)+1e-9;return n
SEG=[os.path.basename(f)[:-4] for f in sorted(glob.glob(K+'k2/*.npy'))][::-1];OFF={};off=0
for s in SEG:
    sa=np.load(f'{K}k2m/arc_{s}.npz')['s'];OFF[s]=(off,sa);off+=sa[-1]
GPS=[s for s in SEG if any(w in s for w in('w038-045','w028-037','w010-027'))]
J=[v['arc'] for v in json.load(open('D:/Kollesis/k3d/gp_arc.json')).values()];CEN=[('join',j) for j in J]+[('ctrl',j+80.0) for j in J]
if __name__=='__main__':
    o='D:/Kollesis/k3d/hf5_raw.json';done=json.load(open(o)) if os.path.exists(o) else {}
    MESH={}
    for s in GPS:
        M=np.stack([tifffile.imread(f'{SM}{s}/{c}.tif') for c in 'xyz'],-1).astype(np.float32);o0,sa=OFF[s];W=M.shape[1]
        ar=o0+np.interp(np.arange(W)*len(sa)/W,np.arange(len(sa)),sa);MESH[s]=(M,normals(M),ar)
    for kind,c in CEN:
        key=f'{kind}_{c:.1f}'
        if key in done:continue
        T=[];H=[];S=[];npts=0
        for s,(M,N,ar) in MESH.items():
            cols=np.flatnonzero(np.abs(ar-c)<=35)
            if not len(cols):continue
            Hh=M.shape[0];rows=sorted({r for q in (Hh//4,Hh//2,3*Hh//4) for r in (q-1,q,q+1)})
            for r in rows:
                cc=cols[(M[r,cols]>0).all(-1)]
                if not len(cc):continue
                P=np.stack([M[r,cc]+off*N[r,cc] for off in range(-16,17)],0)  # (33, n, 3) xyz L2
                v,good=sample(P.reshape(-1,3)[:,[2,1,0]]);v=v.reshape(33,len(cc),3)[None];good=good.reshape(33,len(cc)).all(0)
                p=v[...,0].astype(np.float32);fx=(v[...,1]-127.5)/127.5;fy=(v[...,2]-127.5)/127.5;L=np.hypot(fx,fy)
                hb=clean((p>=32)&(L>=.9));vb=clean((p>=32)&(L<.4))&~hb
                h2=(runs(hb)>=2)[0];st=stack(hb,vb)[0]
                T+=list(np.round(ar[cc[good]]-c,3));H+=h2[good].astype(int).tolist();S+=st[good].astype(int).tolist();npts+=len(cc)
        done[key]=dict(kind=kind,centre=c,t=T,H2=H,S=S)
        json.dump(done,open(o,'w'));print(time.strftime('%H:%M'),key,'points',len(T),'of',npts,'chunks',len(CACHE),'fails',len(FAILS),FAILS[-1:] if FAILS else '',flush=True)
    print('DONE',flush=True)
