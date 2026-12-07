"""WD3 + NK3 exactly as pre-registered (NOTES 'WD3 + NK3 pre-registration', 7 Dec 00:00).
Fibre-width change and sheet-normal kink at tagged H-fibre ends on 1451, from the HF3 raw-chunk cache only (no download).
Writes x2/wd3_items.json and prints the verdicts (redirect to x2/wd3_result.txt)."""
import sys,os,glob,json,time,urllib.request,warnings,numpy as np;warnings.simplefilter('ignore')
sys.path.insert(0,'D:/Kollesis/pylib');sys.path.insert(0,'D:/Kollesis/tools')
import hf3;from hf3 import normals,inside_sign,E,CS
from vc_delta3d import numcodecs as vnc
from scipy.stats import mannwhitneyu,ks_2samp
CD='C:/VesuviusTemp/kol/fibc3/1451/';C={};MISS=[0];DEC=vnc.Delta3D(quant=1,channel_axis='first')
SH=np.array(json.loads(urllib.request.urlopen(hf3.SRC['1451'][0].rsplit('/0/',1)[0]+'/.zarray',timeout=60).read())['shape'][-3:])
def chunk(k):
    if k in C:return C[k]
    fn=CD+'%d_%d_%d'%k;a=None
    if os.path.exists(fn+'.bin'):a=np.frombuffer(DEC.decode(open(fn+'.bin','rb').read()),np.uint8).reshape(6,64,64,64)
    elif not os.path.exists(fn+'.404'):MISS[0]+=1
    if len(C)>300:C.clear()
    C[k]=a;return a
def sample(P):
    q=np.rint(P).astype(np.int64);ok=((q>=0)&(q<SH)).all(1);out=np.zeros((len(q),6),np.uint8);good=np.zeros(len(q),bool)
    qk=q//CS;idx=np.flatnonzero(ok);r=q[ok]%CS;kk=qk[ok]
    for k in np.unique(kk,axis=0):
        a=chunk(tuple(int(v) for v in k))
        if a is None:continue
        m=(kk==k).all(1);rr=r[m];out[idx[m]]=a[:,rr[:,0],rr[:,1],rr[:,2]].T;good[idx[m]]=True
    return out,good
def med(a,sel):
    a=a[:,sel];a=a[np.isfinite(a)];return (float(np.median(a)),a) if len(a)>=20 else (np.nan,a)
def item(i):
    d=np.load(f'D:/Kollesis/x2/s/{i}.npz');G=d['G'].astype(np.float32);Z=d['Z'].astype(np.float32);ci=int(d['ci']);e=E[int(i)]
    rows=np.arange(0,G.shape[0],2);cols=np.arange(0,G.shape[1],8);Q=[];NN=[]
    for r in rows:
        N=normals(G[r]);g=G[r][cols];n=N[cols];z=Z[r][cols];NN.append(n)
        for o in range(-4,5):
            q=g+o*4*n;Q.append(np.c_[z,q[:,1],q[:,0]]/4.0)
    v,good=sample(np.concatenate(Q));v=v.reshape(len(rows),9,len(cols),6);good=good.reshape(len(rows),9,len(cols)).all(1)
    p=v[...,0].astype(np.float32);fx=(v[...,1]-127.5)/127.5;fy=(v[...,2]-127.5)/127.5;L=np.hypot(fx,fy);w=v[...,3].astype(np.float32);pr=p>=32
    W=np.nanmedian(np.where(pr,w,np.nan),1);WH=np.nanmedian(np.where(pr&(L>=.9),w,np.nan),1);W[~good]=np.nan;WH[~good]=np.nan
    j=p.argmax(1);R,Cc=np.meshgrid(np.arange(len(rows)),np.arange(len(cols)),indexing='ij');pm=p[R,j,Cc]
    sx=(v[R,j,Cc,4].astype(np.float32)-127.5)/127.5;sy=(v[R,j,Cc,5].astype(np.float32)-127.5)/127.5;sl=np.hypot(sx,sy);n=np.stack(NN)
    c=np.abs(sx*n[...,0]+sy*n[...,1])/(sl*np.linalg.norm(n,axis=-1)+1e-9);ang=np.degrees(np.arccos(np.clip(c,0,1)))
    ang[~(good&(pm>=32)&(sl>=.2))]=np.nan
    t=(cols-ci)*0.0096*inside_sign(e);ins=(t>=1)&(t<=12);out=(t<=-1)&(t>=-12);near=np.abs(t)<=1;far=(np.abs(t)>=3)&(np.abs(t)<=12)
    wi,ai=med(W,ins);wo,ao=med(W,out);hi,_=med(WH,ins);ho,_=med(WH,out);kn,_=med(ang,near);kf,_=med(ang,far)
    ks=float(ks_2samp(ai,ao).statistic) if len(ai)>=20 and len(ao)>=20 else np.nan
    return dict(item=i,kind=e['kind'],A=abs(wi-wo),S=wi-wo,AH=abs(hi-ho),SH=hi-ho,KS=ks,K=kn-kf,win=wi,wout=wo,kn=kn,kf=kf,
                nw=int(np.isfinite(W).sum()),nk=int(np.isfinite(ang).sum()))
def auc(a,b):
    a=np.array([x for x in a if np.isfinite(x)]);b=np.array([x for x in b if np.isfinite(x)])
    if not len(a) or not len(b):return np.nan,np.nan,len(a),len(b)
    u=mannwhitneyu(a,b,alternative='greater');return u.statistic/len(a)/len(b),u.pvalue,len(a),len(b)
if __name__=='__main__':
    I=sorted(os.path.basename(f)[:-4] for f in glob.glob('D:/Kollesis/x2/s/*.npz'));I=[i for i in I if str(np.load(f'D:/Kollesis/x2/s/{i}.npz')['scroll'])=='1451']
    rows=[];t0=time.time()
    for n,i in enumerate(I):
        rows.append(item(i))
        if n%20==0:print(time.strftime('%H:%M'),n,len(I),'missing chunks',MISS[0],round(time.time()-t0),'s',flush=True,file=sys.stderr)
    json.dump(rows,open('D:/Kollesis/x2/wd3_items.json','w'))
    g=lambda kind,key:[r[key] for r in rows if r['kind']==kind]
    print('1451 items',len(rows),'missing chunks',MISS[0],'NaN A',sum(not np.isfinite(r['A']) for r in rows),'NaN K',sum(not np.isfinite(r['K']) for r in rows))
    for name,key in (('WD3','A'),('NK3','K')):
        a1,p1,n1,n0=auc(g('kol',key),g('end',key));a2,p2,m1,m0=auc(g('kol',key),g('break',key));ok=a1>=.65 and p1<.01 and a2>=.55
        print(f'PRIMARY {name} ({key}) kol vs end AUC {a1:.3f} p {p1:.3g} n {n1}/{n0}; kol vs break AUC {a2:.3f} p {p2:.3g} n {m1}/{m0} ->','PASS' if ok else 'FAIL')
    for key in ('A','AH','KS','K'):
        for x,y in (('kol','end'),('kol','break'),('break','end')):
            a,p,n1,n0=auc(g(x,key),g(y,key));print(f'  {key:2s} {x} vs {y} AUC {a:.3f} p {p:.3g} n {n1}/{n0}')
    for kd in ('kol','end','break'):
        f=lambda key:np.nanmedian(g(kd,key))
        print(f'  {kd:5s} median width in {f("win"):.1f} out {f("wout"):.1f} signed {f("S"):+.2f} (H-only {f("SH"):+.2f}) |dW| {f("A"):.2f} KS {f("KS"):.3f} | angle near {f("kn"):.1f} far {f("kf"):.1f} K {f("K"):+.2f}')
