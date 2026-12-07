"""EYE2 (pre-registered in NOTES): blind 60 mm windows of fibre maps (FB1 cache) on the 3 GP spiral segments; 7 join windows + up to 10 controls."""
import sys,os,glob,json,hashlib,numpy as np,tifffile
from scipy.ndimage import map_coordinates
sys.path.insert(0,'D:/Kollesis/pylib');from vc_delta3d import numcodecs as vnc
from PIL import Image,ImageDraw
K='C:/VesuviusTemp/kol/';CD=K+'fibc/';SM='D:/Kollesis/data/smesh/';OD='D:/Kollesis/blind3/'
GPS=['20260701183126-w038-045','20260701183125-w028-037','20260701183124-w010-027']
SEG=[os.path.basename(f)[:-4] for f in sorted(glob.glob(K+'k2/*.npy'))][::-1];off=0;SA={}
for t in SEG:
    sa=np.load(f'{K}k2m/arc_{t}.npz')['s'];SA[t]=(off,sa);off+=sa[-1]
MESH={s:np.stack([tifffile.imread(f'{SM}{s}/{c}.tif') for c in 'xyz'],-1).astype(np.float32) for s in GPS}
def arcs(s):
    o,sa=SA[s];W=MESH[s].shape[1];sc=W/len(sa);return o+np.interp(np.arange(W)/sc,np.arange(len(sa)),sa)
AR={s:arcs(s) for s in GPS}
def seg_of(a0,a1):
    for s in GPS:
        if AR[s][0]<=a0 and a1<=AR[s][-1]:return s
    return None
J=np.sort(np.array([v['arc'] for v in json.load(open('D:/Kollesis/k3d/gp_arc.json')).values()]))
rng=np.random.default_rng(1207);WMM=60.0;PX=0.0384
CH={}
def chunk(k):
    if k not in CH:
        fn=f'{CD}{k[0]}_{k[1]}_{k[2]}.bin';CH[k]=np.frombuffer(vnc.Delta3D(quant=1,channel_axis='first').decode(open(fn,'rb').read()),np.uint8).reshape(6,64,64,64)[:3].copy() if os.path.exists(fn) else None
    return CH[k]
def render(s,a0):
    M=MESH[s];H=M.shape[0];ar=AR[s];xs=np.arange(0,WMM,PX);cf=np.interp(a0+xs,ar,np.arange(len(ar)))
    bands=[r0 for r0 in range(0,H,256) if r0+64<=H];A=[];B=[];V=[]
    for r0 in bands:
        rf=r0+np.arange(0,64,0.2);R,C=np.meshgrid(rf,cf,indexing='ij')
        P=np.stack([map_coordinates(M[...,k],[R,C],order=1) for k in range(3)],-1);vm=np.stack([map_coordinates((M[...,k]>0).astype(np.float32),[R,C],order=1) for k in range(3)],-1).min(-1)>.99
        dr=np.gradient(P,axis=0);dc=np.gradient(P,axis=1);n=np.cross(dr,dc);n/=np.linalg.norm(n,axis=-1,keepdims=True)+1e-9
        pm=np.zeros(P.shape[:2]);hm=np.zeros(P.shape[:2])
        for o in range(-4,5):
            Q=np.rint((P+o*4*n)/4.0).astype(int)[...,[2,1,0]];Kc=Q//64;q=Q%64;p=np.zeros(P.shape[:2]);L=np.zeros(P.shape[:2])
            keys={tuple(x) for x in Kc[vm].reshape(-1,3)}
            for k in keys:
                a=chunk(k)
                if a is None:continue
                m=vm&(Kc==np.array(k)).all(-1);qq=q[m];v=a[:,qq[:,0],qq[:,1],qq[:,2]];p[m]=v[0];L[m]=np.hypot((v[1]-127.5)/127.5,(v[2]-127.5)/127.5)
            pm=np.maximum(pm,p);hm=np.maximum(hm,np.where(L>=.9,p,0))
        pm[~vm]=0;hm[~vm]=0;A.append(pm);B.append(hm);V.append(vm)
    CH.clear();return A,B,float(np.mean([v.mean() for v in V]))
def to_img(A,B,flr,fud):
    sep=lambda w:np.full((6,w),90.0)
    def stack(X):
        X=[x[::-1] if fud else x for x in X];X=X[::-1] if fud else X;X=[x[:,::-1] if flr else x for x in X]
        out=[];[out.extend([x,sep(x.shape[1])]) for x in X];return np.concatenate(out[:-1],0)
    a=np.clip(stack(A)/200*255,0,255);b=np.clip(stack(B)/200*255,0,255)
    img=np.concatenate([a,np.full((14,a.shape[1]),255.0),b],0).astype(np.uint8);im=Image.fromarray(img).resize((img.shape[1]//2,img.shape[0]//2),Image.BILINEAR).convert('RGB')
    top=Image.new('RGB',(im.width,26),(255,255,255));d=ImageDraw.Draw(top)
    for mm in range(0,61,5):
        x=int(mm/PX/2);d.line([(x,14 if mm%10 else 6),(x,25)],fill=(0,0,0),width=1)
        if mm%10==0:d.text((min(x+2,im.width-18),0),str(mm),fill=(0,0,0))
    out=Image.new('RGB',(im.width,im.height+26),(255,255,255));out.paste(top,(0,0));out.paste(im,(0,26));return out
items=[]
for j in J:
    u=rng.uniform(10,50);a0=j-u;s=seg_of(a0,a0+WMM);items.append(dict(join=True,arc=float(j),a0=float(a0),seg=s,u=float(u)))
taken=[(it['a0'],it['a0']+WMM) for it in items]
for a0 in rng.uniform(10251,11561-WMM,400):
    if sum(1 for it in items if not it['join'])>=10:break
    a1=a0+WMM
    if np.min(np.minimum(abs(J-a0),abs(J-a1)))<15 or any((J>a0)&(J<a1)):continue
    if any(not(a1<=x0 or a0>=x1) for x0,x1 in taken):continue
    s=seg_of(a0,a1)
    if s is None:continue
    items.append(dict(join=False,a0=float(a0),seg=s));taken.append((a0,a1))
order=rng.permutation(len(items));key=[]
for k,ix in enumerate(order):
    it=items[ix];wid=f'w{k:02d}';flr,fud=bool(rng.integers(2)),bool(rng.integers(2))
    if it['seg'] is None:key.append(dict(id=wid,**it,dropped='crosses segment',flip_lr=flr,flip_ud=fud));print(wid,'dropped (segment)');continue
    A,B,vf=render(it['seg'],it['a0'])
    if vf<.40:key.append(dict(id=wid,**it,dropped=f'valid {vf:.2f}',flip_lr=flr,flip_ud=fud));print(wid,'dropped (valid)');continue
    to_img(A,B,flr,fud).save(f'{OD}img/{wid}.png');jm=None
    if it['join']:jm=(WMM-it['u']) if flr else it['u']
    key.append(dict(id=wid,**it,valid=vf,flip_lr=flr,flip_ud=fud,join_mm=jm));print(wid,'saved',flush=True)
kb=json.dumps(dict(key=key),indent=0).encode();open(OD+'KEY_do_not_open.json','wb').write(kb);open(OD+'key_sha256.txt','w').write(hashlib.sha256(kb).hexdigest()+'\n')
print('windows',len(key),'saved',sum(1 for k in key if 'dropped' not in k),'key sha',hashlib.sha256(kb).hexdigest()[:12])
