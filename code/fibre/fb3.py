"""FB3 (pre-registered in NOTES): fibre presence inside vs outside of tagged fibre ends, on the frozen X2 surfaces. CPU + network."""
import sys,os,glob,json,time,numpy as np,urllib.request,concurrent.futures as cf
sys.path.insert(0,'D:/Kollesis/pylib');sys.path.insert(0,'D:/Kollesis/tools');from vc_delta3d import numcodecs as vnc;from surf2 import normals
B='https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/'
SRC={'1451':(B+'PHerc1451/representations/predictions/fibers/20260319101107-fibers-20261018133330-L1/PHerc1451-20260319101107-las-sd1-a4663de6.zarr/sd2/4/0/','multi'),
     '0139':(B+'PHerc0139/representations/predictions/fibers/20260102150214-fibers-20260915212757-L1/PHerc0139-20260102150214-las-sd1-59ad8624_presence.ome.zarr/4/','single')}
E=json.load(open('D:/Kollesis/data/ends3.json'));FD='C:/VesuviusTemp/kol/fib/';CACHE={};FAILS=[]
def meta(sc):
    u,kind=SRC[sc];m=json.loads(urllib.request.urlopen(u.rsplit('/0/',1)[0]+'/.zarray' if kind=='multi' else u+'.zarray',timeout=60).read());return m
def fetch(sc,k):
    u,kind=SRC[sc];sep=META[sc].get('dimension_separator','.');key=sep.join(map(str,k)) if kind=='single' else '/'.join(map(str,k))
    err=''
    for t in range(8):
        try:
            b=urllib.request.urlopen(u+key,timeout=120).read()
            if kind=='multi':return k,np.frombuffer(vnc.Delta3D(quant=1,channel_axis='first').decode(b),np.uint8).reshape(6,64,64,64)[0].copy()
            comp=META[sc]['compressor'];import numcodecs
            if comp and comp.get('id')=='vc-delta3d':return k,np.frombuffer(vnc.Delta3D(quant=1).decode(b),np.uint8).reshape(META[sc]['chunks']).copy()
            c=numcodecs.get_codec(comp) if comp else None;return k,np.frombuffer(c.decode(b) if c else b,np.dtype(META[sc]['dtype'])).reshape(META[sc]['chunks']).copy()
        except urllib.error.HTTPError as e:
            if e.code in(403,404):return k,None
            err=repr(e)
        except Exception as e:err=repr(e);time.sleep(2+2*t)
    FAILS.append((sc,k,err[:120]));return k,None
def sample(sc,P):
    cs=np.array(META[sc]['chunks'][-3:]);sh=np.array(META[sc]['shape'][-3:]);q=np.rint(P).astype(np.int64);ok=((q>=0)&(q<sh)).all(1);out=np.zeros(len(q),np.float32)
    qk=q//cs;keys=[tuple(int(v) for v in x) for x in np.unique(qk[ok],axis=0)];need=[k for k in keys if (sc,k) not in CACHE]
    with cf.ThreadPoolExecutor(16) as ex:
        for k,a in ex.map(lambda k:fetch(sc,k),need):CACHE[(sc,k)]=a
    idx=np.flatnonzero(ok);r=q[ok]%cs;kk=qk[ok]
    for k in keys:
        a=CACHE[(sc,k)]
        if a is None:continue
        m=(kk==np.array(k)).all(1);rr=r[m];out[idx[m]]=a[rr[:,0],rr[:,1],rr[:,2]]
    return out
def inside_sign(e):
    d=json.load(open(f"{FD}{e['scroll']}_fibers/{e['f']}"));L=np.array(d['line_points'])/4;p=np.array(e['pos'])/4
    s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(L,axis=0),axis=1))];j=np.argmin(((L-p)**2).sum(1));return 1 if s[-1]-s[j]>=s[j] else -1  # +1: inside = increasing index
def item(i):
    d=np.load(f'D:/Kollesis/x2/s/{i}.npz');G=d['G'].astype(np.float32);Z=d['Z'].astype(np.float32);ci=int(d['ci']);sc=str(d['scroll']);e=E[int(i)]
    rows=np.arange(0,G.shape[0],2);cols=np.arange(0,G.shape[1],8);Q=[]
    for r in rows:
        N=normals(G[r]);g=G[r][cols];n=N[cols];z=Z[r][cols]
        for o in range(-4,5):
            q=g+o*4*n;Q.append(np.c_[z,q[:,1],q[:,0]]/4.0)
    v=sample(sc,np.concatenate(Q)).reshape(len(rows),9,len(cols));Ps=v.sum(1)/255
    t=(cols-ci)*0.0096*inside_sign(e)  # t>0 = inside (toward the longer part of the trace)
    # trace index direction == G column direction (seed() keeps line order)
    return dict(item=i,scroll=sc,kind=e['kind'],t=t.tolist(),Ps=Ps.tolist())
if __name__=='__main__':
    META={s:meta(s) for s in SRC};out={}
    I=sorted(os.path.basename(f)[:-4] for f in glob.glob('D:/Kollesis/x2/s/*.npz'))
    I=[i for i in I if str(np.load(f'D:/Kollesis/x2/s/{i}.npz')['scroll'])=='1451']+[i for i in I if str(np.load(f'D:/Kollesis/x2/s/{i}.npz')['scroll'])=='0139']
    if len(sys.argv)>1:I=I[:int(sys.argv[1])]
    o='D:/Kollesis/x2/fb3_raw.json';done=json.load(open(o)) if os.path.exists(o) else {}
    for n,i in enumerate(I):
        if i in done:continue
        done[i]=item(i)
        if n%10==0:json.dump(done,open(o,'w'));print(time.strftime('%H:%M'),n,i,'chunks',len(CACHE),'fails',len(FAILS),flush=True)
        if len(CACHE)>6000:CACHE.clear()
    json.dump(done,open(o,'w'));print('DONE',len(done),'fails',len(FAILS),flush=True)
