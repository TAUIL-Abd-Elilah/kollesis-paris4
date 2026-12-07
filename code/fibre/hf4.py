"""HF4 sampler (pre-registered in NOTES 'HF4 pre-registration', 7 Dec 00:20): HF3 at the fibre model's native 9.6 um level (sd2/2), 1451 only.
Raw chunks cached on C:/VesuviusTemp/kol/fibc4/1451/. Usage: hf4.py [max_items] -> x2/hf4_raw.json (HF4_OUT overrides)."""
import sys,os,glob,json,time,numpy as np,urllib.request,concurrent.futures as cf
sys.path.insert(0,'D:/Kollesis/pylib');sys.path.insert(0,'D:/Kollesis/tools');from vc_delta3d import numcodecs as vnc;from surf2 import normals
U='https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1451/representations/predictions/fibers/20260319101107-fibers-20261018133330-L1/PHerc1451-20260319101107-las-sd1-a4663de6.zarr/sd2/2/'
E=json.load(open('D:/Kollesis/data/ends3.json'));FD='C:/VesuviusTemp/kol/fib/';CD='C:/VesuviusTemp/kol/fibc4/1451/';os.makedirs(CD,exist_ok=True)
CS=np.array([64,64,64]);CACHE={};FAILS=[];DEC=vnc.Delta3D(quant=1,channel_axis='first');SH=None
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
    return out,good
def clean(b):  # b: (..., offsets, cols) bool along axis -2: close 1-offset gaps, then drop runs shorter than 2 offsets
    c=b.copy();c[...,1:-1,:]|=b[...,:-2,:]&b[...,2:,:]
    s=np.zeros_like(c);n=c.shape[-2]
    for o in range(n):
        left=c[...,o-1,:] if o>0 else np.zeros_like(c[...,0,:]);right=c[...,o+1,:] if o<n-1 else np.zeros_like(c[...,0,:])
        s[...,o,:]=c[...,o,:]&(left|right)
    return s
def runs(b):
    z=np.zeros(b.shape[:-2]+(1,b.shape[-1]),bool);return (np.diff(np.concatenate([z,b],-2).astype(np.int8),axis=-2)==1).sum(-2)
def stack(h,v):  # H run, then V run, then H run along the offsets (either direction is the same pattern)
    lab=np.where(h,1,np.where(v,2,0));R,O,C=lab.shape;out=np.zeros((R,C),bool)
    for r in range(R):
        for c in range(C):
            s=[x for x in lab[r,:,c] if x];t=[x for i,x in enumerate(s) if i==0 or x!=s[i-1]]
            out[r,c]=any(t[i]==1 and t[i+1]==2 and t[i+2]==1 for i in range(len(t)-2))
    return out
def inside_sign(e):
    d=json.load(open(f"{FD}{e['scroll']}_fibers/{e['f']}"));L=np.array(d['line_points'])/4;p=np.array(e['pos'])/4
    s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(L,axis=0),axis=1))];j=np.argmin(((L-p)**2).sum(1));return 1 if s[-1]-s[j]>=s[j] else -1
def item(i):
    d=np.load(f'D:/Kollesis/x2/s/{i}.npz');G=d['G'].astype(np.float32);Z=d['Z'].astype(np.float32);ci=int(d['ci']);e=E[int(i)]
    mid=G.shape[0]//2;rows=np.arange(mid-2,mid+3);c0=max(0,ci-834);c1=min(G.shape[1],ci+835);cols=np.arange(c0,c1,4);Q=[];TG=[]
    for r in rows:
        N=normals(G[r]);g=G[r][cols];n=N[cols];z=Z[r][cols];tg=np.gradient(G[r],axis=0)[cols];TG.append(tg/(np.linalg.norm(tg,axis=1,keepdims=True)+1e-9))
        for o in range(-16,17):
            q=g+o*n;Q.append(np.c_[z,q[:,1],q[:,0]])
    v,good=sample(np.concatenate(Q));v=v.reshape(len(rows),33,len(cols),3);good=good.reshape(len(rows),33,len(cols)).all(1)
    p=v[...,0].astype(np.float32);fx=(v[...,1]-127.5)/127.5;fy=(v[...,2]-127.5)/127.5;L=np.hypot(fx,fy)
    hb=clean((p>=32)&(L>=.9));vb=clean((p>=32)&(L<.4))&~hb
    H2=(runs(hb)>=2).astype(np.int8);S=stack(hb,vb).astype(np.int8);H2[~good]=-1;S[~good]=-1
    rm=2;j=p[rm].argmax(0);pm=p[rm][j,np.arange(len(cols))];Lb=L[rm][j,np.arange(len(cols))]
    fu=np.stack([fx[rm][j,np.arange(len(cols))],fy[rm][j,np.arange(len(cols))]],1);fu/=np.linalg.norm(fu,axis=1,keepdims=True)+1e-9
    cb=np.abs((fu*TG[rm]).sum(1));ms=(pm>=32)&good[rm];sem=np.round(np.c_[Lb[ms],cb[ms]],3).tolist()
    t=(cols-ci)*0.0096*inside_sign(e)
    return dict(item=i,scroll='1451',kind=e['kind'],t=np.round(t,4).tolist(),H2=H2.tolist(),S=S.tolist(),sem=sem)
if __name__=='__main__':
    mx=int(sys.argv[1]) if len(sys.argv)>1 else None
    SH=np.array(json.loads(urllib.request.urlopen(U+'.zarray',timeout=60).read())['shape'][-3:])
    I=sorted(os.path.basename(f)[:-4] for f in glob.glob('D:/Kollesis/x2/s/*.npz'));I=[i for i in I if str(np.load(f'D:/Kollesis/x2/s/{i}.npz')['scroll'])=='1451']
    if mx:I=I[:mx]
    o=os.environ.get('HF4_OUT','D:/Kollesis/x2/hf4_raw.json');done=json.load(open(o)) if os.path.exists(o) else {}
    for n,i in enumerate(I):
        if i in done:continue
        done[i]=item(i)
        if n%10==0 or n==len(I)-1:json.dump(done,open(o,'w'));print(time.strftime('%H:%M'),n,i,'chunks',len(CACHE),'fails',len(FAILS),FAILS[-1:] if FAILS else '',flush=True)
        if len(CACHE)>400:CACHE.clear()
    json.dump(done,open(o,'w'));print('DONE',flush=True)
