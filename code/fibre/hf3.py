"""HF3 (pre-registered in NOTES): two horizontal-fibre layers inside vs outside tagged fibre ends, on the frozen X2 surfaces (points as FB3).
Raw chunks cached on C:/VesuviusTemp/kol/fibc3/. Usage: hf3.py [1451|0139] [max_items]  -> x2/hf3_raw.json (HF3_OUT overrides)."""
import sys,os,glob,json,time,numpy as np,urllib.request,concurrent.futures as cf,numcodecs
sys.path.insert(0,'D:/Kollesis/pylib');sys.path.insert(0,'D:/Kollesis/tools');from vc_delta3d import numcodecs as vnc;from surf2 import normals
B='https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/'
P0139=B+'PHerc0139/representations/predictions/fibers/20260102150214-fibers-20260915212757-L1/PHerc0139-20260102150214-las-sd1-59ad8624_%s.ome.zarr/4/'
SRC={'1451':[B+'PHerc1451/representations/predictions/fibers/20260319101107-fibers-20261018133330-L1/PHerc1451-20260319101107-las-sd1-a4663de6.zarr/sd2/4/0/'],
     '0139':[P0139%'presence',P0139%'nx',P0139%'ny']}
SH={'1451':None,'0139':np.array([4810,1657,1657])};CS=np.array([64,64,64])
E=json.load(open('D:/Kollesis/data/ends3.json'));FD='C:/VesuviusTemp/kol/fib/';CD='C:/VesuviusTemp/kol/fibc3/';CACHE={};FAILS=[];BLOSC=numcodecs.Blosc(cname='zstd',clevel=3,shuffle=1)
def raw(u,key,fn):
    if os.path.exists(fn+'.404'):return None
    if os.path.exists(fn+'.bin'):return open(fn+'.bin','rb').read()
    err=''
    for t in range(8):
        try:
            b=urllib.request.urlopen(u+key,timeout=120).read();open(fn+'.tmp','wb').write(b);os.replace(fn+'.tmp',fn+'.bin');return b
        except urllib.error.HTTPError as e:
            if e.code in(403,404):open(fn+'.404','w').close();return None
            err=repr(e)
        except Exception as e:err=repr(e);time.sleep(2+2*t)
    FAILS.append((u[-40:],key,err[:100]));return 'FAIL'
def fetch(sc,k):
    key='/'.join(map(str,k))
    if sc=='1451':
        d=CD+'1451/';os.makedirs(d,exist_ok=True);b=raw(SRC[sc][0],key,d+'%d_%d_%d'%k)
        if b is None or b=='FAIL':return k,None
        return k,np.frombuffer(vnc.Delta3D(quant=1,channel_axis='first').decode(b),np.uint8).reshape(6,64,64,64)[:3].copy()
    out=[]
    for ch,u in zip(('presence','nx','ny'),SRC[sc]):
        d=CD+'0139_'+ch+'/';os.makedirs(d,exist_ok=True);b=raw(u,key,d+'%d_%d_%d'%k)
        if b is None or b=='FAIL':return k,None
        out.append(np.frombuffer(BLOSC.decode(b),np.uint8).reshape(64,64,64))
    return k,np.stack(out)
def sample(sc,P):
    q=np.rint(P).astype(np.int64);ok=((q>=0)&(q<SH[sc])).all(1);out=np.zeros((len(q),3),np.uint8);good=np.zeros(len(q),bool)
    qk=q//CS;keys=[tuple(int(v) for v in x) for x in np.unique(qk[ok],axis=0)];need=[k for k in keys if (sc,k) not in CACHE]
    with cf.ThreadPoolExecutor(16) as ex:
        for k,a in ex.map(lambda k:fetch(sc,k),need):CACHE[(sc,k)]=a
    idx=np.flatnonzero(ok);r=q[ok]%CS;kk=qk[ok]
    for k in keys:
        a=CACHE[(sc,k)]
        if a is None:continue
        m=(kk==np.array(k)).all(1);rr=r[m];out[idx[m]]=a[:,rr[:,0],rr[:,1],rr[:,2]].T;good[idx[m]]=True
    return out,good
def inside_sign(e):
    d=json.load(open(f"{FD}{e['scroll']}_fibers/{e['f']}"));L=np.array(d['line_points'])/4;p=np.array(e['pos'])/4
    s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(L,axis=0),axis=1))];j=np.argmin(((L-p)**2).sum(1));return 1 if s[-1]-s[j]>=s[j] else -1
def item(i):
    d=np.load(f'D:/Kollesis/x2/s/{i}.npz');G=d['G'].astype(np.float32);Z=d['Z'].astype(np.float32);ci=int(d['ci']);sc=str(d['scroll']);e=E[int(i)]
    rows=np.arange(0,G.shape[0],2);cols=np.arange(0,G.shape[1],8);Q=[];TG=[]
    for r in rows:
        N=normals(G[r]);g=G[r][cols];n=N[cols];z=Z[r][cols];tg=np.gradient(G[r],axis=0)[cols];TG.append(tg/(np.linalg.norm(tg,axis=1,keepdims=True)+1e-9))
        for o in range(-4,5):
            q=g+o*4*n;Q.append(np.c_[z,q[:,1],q[:,0]]/4.0)
    v,good=sample(sc,np.concatenate(Q));v=v.reshape(len(rows),9,len(cols),3);good=good.reshape(len(rows),9,len(cols)).all(1)
    p=v[...,0].astype(np.float32);fx=(v[...,1]-127.5)/127.5;fy=(v[...,2]-127.5)/127.5;L=np.hypot(fx,fy)
    Hh=np.where(L>=.9,p,0);hb=Hh>=32;d1=np.diff(np.concatenate([np.zeros((len(rows),1,len(cols)),bool),hb],1).astype(np.int8),axis=1);nr=(d1==1).sum(1)
    H2=np.where(good,(nr>=2).astype(np.float32),np.nan);Hs=np.where(good,Hh.sum(1)/255,np.nan)
    rm=np.argmin(abs(rows-G.shape[0]//2));j=p[rm].argmax(0);pm=p[rm][j,np.arange(len(cols))];Lb=L[rm][j,np.arange(len(cols))]
    fu=np.stack([fx[rm][j,np.arange(len(cols))],fy[rm][j,np.arange(len(cols))]],1);fu/=np.linalg.norm(fu,axis=1,keepdims=True)+1e-9
    cb=np.abs((fu*TG[rm]).sum(1));ms=(pm>=32)&good[rm];sem=np.round(np.c_[Lb[ms],cb[ms]],3).tolist()
    t=(cols-ci)*0.0096*inside_sign(e)
    return dict(item=i,scroll=sc,kind=e['kind'],t=t.tolist(),H2=np.where(np.isnan(H2),-1,H2).astype(int).tolist(),Hs=np.round(np.nan_to_num(Hs,nan=-1),3).tolist(),sem=sem)
if __name__=='__main__':
    want=sys.argv[1] if len(sys.argv)>1 else None;mx=int(sys.argv[2]) if len(sys.argv)>2 else None
    if '1451' in SRC and SH['1451'] is None:
        m=json.loads(urllib.request.urlopen(SRC['1451'][0].rsplit('/0/',1)[0]+'/.zarray',timeout=60).read());SH['1451']=np.array(m['shape'][-3:])
    I=sorted(os.path.basename(f)[:-4] for f in glob.glob('D:/Kollesis/x2/s/*.npz'));I=[i for i in I if want is None or str(np.load(f'D:/Kollesis/x2/s/{i}.npz')['scroll'])==want]
    if mx:I=I[:mx]
    o=os.environ.get('HF3_OUT','D:/Kollesis/x2/hf3_raw.json');done=json.load(open(o)) if os.path.exists(o) else {}
    for n,i in enumerate(I):
        if i in done:continue
        done[i]=item(i)
        if n%10==0 or n==len(I)-1:json.dump(done,open(o,'w'));print(time.strftime('%H:%M'),want,n,i,'chunks',len(CACHE),'fails',len(FAILS),FAILS[-1:] if FAILS else '',flush=True)
        if len(CACHE)>3000:CACHE.clear()
    json.dump(done,open(o,'w'));print('DONE',want,flush=True)
