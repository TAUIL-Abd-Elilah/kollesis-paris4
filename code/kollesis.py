"""O1 outward self-training (NOTES 'O1', registered before any model exists).
k5.py labels <scoredir> <lo> <hi> <out.json>        pseudo-labels in ring [lo,hi)
k5.py train <prefix> <labels.json>[,<labels2.json>] train 5 seeds -> <prefix>_m{k}.pt
k5.py score <prefix> <scoredir>                     score all Paris 4 spiral segments
k5.py test <scoredir> <hi>                          registered statistic on arc < hi
k5.py placebo <k> <labels.json> <out.json>          random labels in the same ring
"""
import sys,glob,os,json,numpy as np,torch,torch.nn as nn,torch.nn.functional as F
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)));K=os.environ.get('KOL_DATA','data').rstrip('/')+'/';O=K+'k2/';px=.0768;PW,PH=392,130;dev='cuda' if torch.cuda.is_available() else 'cpu'
import warnings;warnings.simplefilter('ignore')
def blk(i,o):return nn.Sequential(nn.Conv2d(i,o,3,stride=2,padding=1),nn.GroupNorm(8,o),nn.GELU(),nn.Conv2d(o,o,3,padding=1),nn.GroupNorm(8,o),nn.GELU())
def net():return nn.Sequential(blk(9,24),blk(24,48),blk(48,48),blk(48,48),nn.AdaptiveAvgPool2d((1,5)),nn.Flatten(),nn.Dropout(.5),nn.Linear(240,1))
SEG=[os.path.basename(f)[:-4] for f in sorted(glob.glob(O+'*.npy'))][::-1]
def frame():
    """segment -> (off, s) so arc(x) = off + interp(x/2.5, idx, s); plus global s_, th for the angle guard. Same as k2_score test."""
    F_={};S_,TH=[],[];off=0;thoff=0
    for s in SEG:
        z=np.load(f'{K}k2m/arc_{s}.npz');F_[s]=(off,z['s']);S_.append(off+z['s'][:len(z['th'])]);TH.append(thoff+z['th']-z['th'][0]);thoff=TH[-1][-1];off+=z['s'][-1]
    return F_,np.concatenate(S_),np.concatenate(TH)
FR,S_,TH=frame()
def arcx(s,x):off,z=FR[s];return off+np.interp(np.asarray(x)/2.5,np.arange(len(z)),z)
def prof(sd):
    A,V,U,DN=[],[],[],[]
    for s in SEG:
        if not os.path.exists(f'{sd}/{s}_score.npz'):continue
        q=np.load(f'{sd}/{s}_score.npz');S=q['S'];n=np.isfinite(S).sum(0);h=len(S)//2;g=n>=8
        A.append(arcx(s,q['xs'])[g]);V.append(np.nanmedian(S,0)[g]);U.append(np.nanmedian(S[:h],0)[g]);DN.append(np.nanmedian(S[h:],0)[g])
    return map(np.concatenate,(A,V,U,DN))
def nms(a,v,n,keep=None):
    pk=[]
    for i in np.argsort(-v):
        if keep is not None and not keep[i]:continue
        if all(abs(a[i]-p)>=30 for p in pk):pk.append(a[i])
        if len(pk)==n:break
    return np.sort(pk)
def norm(x):
    g=x>-8;n_=g.sum((2,3),keepdim=True).clamp(min=1);mu=(x*g).sum((2,3),keepdim=True)/n_;sd_=(((x-mu)*g)**2).sum((2,3),keepdim=True).div(n_).sqrt();return torch.where(g,(x-mu)/(sd_+.1),torch.zeros_like(x))
def prep(a):
    v=a[4]>8;m=a[:,v].mean(1)[:,None,None];sd=a[:,v].std(1)[:,None,None];return np.where(a>0,(a-m)/sd,-9).astype(np.float32),v
md=sys.argv[1]
if md=='labels':
    sd,lo,hi,out=sys.argv[2],float(sys.argv[3]),float(sys.argv[4]),sys.argv[5];a,V,U,DN=prof(sd)
    if os.environ.get('ANGLE'):
        # subtract the same-angle score on turns +-1,+-2 (radial cracks/folds repeat per turn; joins drift). 5 mm binned profiles.
        o_=np.argsort(TH);b_=np.arange(np.floor(a.min()),a.max()+5,5)
        def bp(x):
            i=np.digitize(a,b_)-1;c=np.bincount(i,None,len(b_));q=np.bincount(i,x,len(b_))/np.maximum(c,1);q[c==0]=np.nan;return q
        th=np.interp(a,S_,TH)
        def res(x):
            q=bp(x);nb=[]
            for j in[int(x) for x in os.environ.get('NB','-2,-1,1,2').split(',')]:
                aj=np.interp(th+2*np.pi*j,TH[o_],S_[o_],left=np.nan,right=np.nan);k=np.digitize(aj,b_)-1;ok=np.isfinite(aj)&(k>=0)&(k<len(b_))
                v=np.full(len(a),np.nan);v[ok]=q[k[ok]];nb.append(v)
            return x-np.nanmean(nb,0)
        V,U,DN=res(V),res(U),res(DN);g_=np.isfinite(V)&np.isfinite(U)&np.isfinite(DN);a,V,U,DN=a[g_],V[g_],U[g_],DN[g_]
    r=(a>=lo)&(a<hi)
    if os.environ.get('VOID'):
        # drop candidates on tear/void edges: invalid fraction within +-10 mm (rows with any valid pixel) > VOID
        AA,VF=[],[];w=int(round(float(os.environ.get('VW','15'))/px))
        for s in SEG:
            v=np.load(f'{O}{s}.npy',mmap_mode='r')[4]>0;cs=np.concatenate([np.zeros((v.shape[0],1)),np.cumsum(v,1)],1);xs=np.arange(v.shape[1])
            l_=np.clip(xs-w,0,v.shape[1]);h_=np.clip(xs+w,0,v.shape[1]);cnt=cs[:,h_]-cs[:,l_];has=cnt>0
            f=1-(cnt*has).sum(0)/np.maximum((has*(h_-l_)[None]).sum(0),1);AA.append(arcx(s,xs));VF.append(f)
        AA,VF=np.concatenate(AA),np.concatenate(VF);o2=np.argsort(AA);vfa=np.interp(a,AA[o2],VF[o2]);r=r&(vfa<=float(os.environ['VOID']))
        print('void filter kept',int(r.sum()),'of',int(((a>=lo)&(a<hi)).sum()))
    keep=r if os.environ.get('RELAX') else r&(U>=np.nanpercentile(U[r],75))&(DN>=np.nanpercentile(DN[r],75));n=int(round((hi-lo)/150));pk=nms(a,V,n,keep)
    json.dump(dict(lo=lo,hi=hi,labels=pk.tolist()),open(out,'w'));print('labels',n,pk.round(0).tolist())
elif md=='placebo':
    k,src,out=int(sys.argv[2]),sys.argv[3],sys.argv[4];L=json.load(open(src));rng=np.random.default_rng(k);n=len(L['labels'])
    while True:
        p=np.sort(rng.uniform(L['lo'],L['hi'],n))
        if np.diff(p).min()>=60:break
    json.dump(dict(lo=L['lo'],hi=L['hi'],labels=p.tolist()),open(out,'w'));print('placebo',p.round(0).tolist())
elif md=='train':
    pre=sys.argv[2];RS=[json.load(open(f)) for f in sys.argv[3].split(',')]
    A=dict([('20230929220926',.583),('20231005123336',.485),('20231007101619',.369),('20231210121321',.207),('20231012184424',.676),('20231022170901',.525),('20230702185753',.59)]);OFF=dict(zip(A,[0]*7 if os.environ.get('RAW') else [7.9,-17.3,-3.1,5.0,5.1,14.7,-1.1]))
    SRC={}  # name -> (tensor, cand yx, d)
    NEGA=None
    if os.environ.get('NEGL'):
        NEGA=np.array(sum([json.load(open(f))['labels'] for f in os.environ['NEGL'].split(',')],[]),float)
        for f in os.environ['NEGL'].split(','):RS.append(dict(lo=json.load(open(f))['lo'],hi=json.load(open(f))['hi'],labels=[]))
    for s,f in ({} if os.environ.get('NOGP') else {q:w for q,w in A.items() if q!=os.environ.get('EXCL')}).items():
        a=np.load(f'{K}gp/flat/{s}_L4.npz')['sl'].astype(np.float32);W0=a.shape[2];H,W=a.shape[1]//2*2,W0//2*2;a=a[:,:H,:W].reshape(9,H//2,2,W//2,2).mean((2,4));a,v=prep(a);j=f*W0*.0384+OFF[s]
        o=[(y,x) for y in range(0,v.shape[0]-PH,16) for x in range(PW//2,v.shape[1]-PW//2,16) if v[y:y+PH:8,x-PW//2:x+PW//2:8].mean()>=.98];o=np.array(o);SRC['gp'+s]=(torch.as_tensor(a,device=dev),o,abs(o[:,1]*px-j))
    for s in SEG:
        x=np.arange(PW//2,10**5);off,z=FR[s];xmax=int(len(z)*2.5)-PW//2;x=x[x<xmax];ar=arcx(s,x);inr=np.zeros(len(x),bool);lab=[]
        for R in RS:inr|=(ar>=R['lo'])&(ar<R['hi']);lab+=R['labels']
        if not inr.any():continue
        x0,x1=x[inr].min()-PW//2,x[inr].max()+PW//2+1;a=np.load(f'{O}{s}.npy',mmap_mode='r');x1=min(x1,a.shape[2]);a,v=prep(np.asarray(a[:,:,x0:x1]).astype(np.float32));lab=np.array(lab);o=[]
        for y in range(0,v.shape[0]-PH,16):
            for xx in range(PW//2,v.shape[1]-PW//2,16):
                A_=arcx(s,xx+x0)
                if any((A_>=R['lo'])&(A_<R['hi']) for R in RS) and v[y:y+PH:8,xx-PW//2:xx+PW//2:8].mean()>=.98:o.append((y,xx))
        if not o:continue
        o=np.array(o);ao=arcx(s,o[:,1]+x0);d=abs(ao[:,None]-lab[None]).min(1)
        if os.environ.get('IGN'):
            ig=np.array([float(v) for v in os.environ['IGN'].split(',')]);keep_=abs(ao[:,None]-ig[None]).min(1)>25;o,ao,d=o[keep_],ao[keep_],d[keep_]
        if NEGA is not None:
            dn=abs(ao[:,None]-NEGA[None]).min(1) if len(NEGA) else np.full(len(ao),1e9);d=np.where(dn<8,-1.0,d)  # -1 = hard negative (tear)
        SRC[s]=(torch.as_tensor(a,device=dev),o,d);del a
    print('sources',{q:(int(((SRC[q][2]>=0)&(SRC[q][2]<8)).sum()),int((SRC[q][2]>25).sum()),int((SRC[q][2]<0).sum())) for q in SRC},flush=True)
    rng=np.random.default_rng(0)
    for seed in range(5):
        torch.manual_seed(seed);n=net().to(dev);N=600;op=torch.optim.AdamW(n.parameters(),1e-3,weight_decay=.05);sc=torch.optim.lr_scheduler.OneCycleLR(op,1e-3,total_steps=N)
        for st in range(N):
            xs,ys=[],[]
            for q,(t,c,d) in SRC.items():
                P=np.flatnonzero((d>=0)&(d<8));Q=np.flatnonzero(d>25);Nh=np.flatnonzero(d<0)
                if len(Nh):xs.append(norm(torch.stack([t[:,y:y+PH,x-PW//2:x+PW//2] for y,x in c[rng.choice(Nh,3)]])));ys+=[0,0,0]
                if len(P)==0 or len(Q)==0:continue
                i=np.r_[rng.choice(P,3),rng.choice(Q,3)];xs.append(norm(torch.stack([t[:,y:y+PH,x-PW//2:x+PW//2] for y,x in c[i]])));ys+=[1,1,1,0,0,0]
            x=torch.cat(xs);y=torch.tensor(ys,device=dev).float()
            if rng.random()<.5:x=x.flip(3)
            if rng.random()<.5:x=x.flip(2)
            x=torch.roll(x,int(rng.integers(-1,2)),1)*(torch.rand(len(x),9,1,1,device=dev)>.1)*(.7+.6*torch.rand(len(x),1,1,1,device=dev))+.4*torch.rand(len(x),1,1,1,device=dev)-.2
            l=F.binary_cross_entropy_with_logits(n(x)[:,0],y);op.zero_grad();l.backward();op.step();sc.step()
        torch.save(n.state_dict(),f'{pre}_m{seed}.pt');print(seed,round(l.item(),3),flush=True)
    print('TRAIN DONE')
elif md=='score':
    pre,sd=sys.argv[2],sys.argv[3];os.makedirs(sd,exist_ok=True);N=[]
    for k in range(5):n=net().to(dev);n.load_state_dict(torch.load(f'{pre}_m{k}.pt',map_location=dev));n.eval();N.append(n)
    for s in SEG:
        if os.environ.get('ONLY') and s not in os.environ['ONLY']:continue
        o=f'{sd}/{s}_score.npz'
        if os.path.exists(o):continue
        a,v=prep(np.load(f'{O}{s}.npy').astype(np.float32));t=torch.as_tensor(a);_,H,W=a.shape
        ys=range(0,H-PH,52);xs=range(PW//2,W-PW//2,26);S=np.full((len(ys),len(xs)),np.nan,np.float32);B=[]
        for i,y in enumerate(ys):
            for j,x in enumerate(xs):
                if v[y:y+PH:8,x-PW//2:x+PW//2:8].mean()>=.98:B.append((i,j,y,x))
        with torch.no_grad():
            for k in range(0,len(B),128):
                b=B[k:k+128];x=norm(torch.stack([t[:,y:y+PH,c-PW//2:c+PW//2] for _,_,y,c in b]).to(dev));l=sum(n(x)[:,0] for n in N).cpu().numpy()
                for (i,j,_,_),z in zip(b,l):S[i,j]=z
        np.savez(o,S=S,xs=np.array(list(xs)),ys=np.array(list(ys)));print(s,flush=True)
    print('SCORED')
elif md=='gpauc':
    A=dict([('20230929220926',.583),('20231005123336',.485),('20231007101619',.369),('20231210121321',.207),('20231012184424',.676),('20231022170901',.525),('20230702185753',.59)]);from sklearn.metrics import roc_auc_score;OFF=dict(zip(A,[0]*7 if os.environ.get('RAW') else [7.9,-17.3,-3.1,5.0,5.1,14.7,-1.1]));pre=sys.argv[2];N=[]
    for k in range(5):n=net().to(dev);n.load_state_dict(torch.load(f'{pre}_m{k}.pt',map_location=dev));n.eval();N.append(n)
    R=[]
    for s,f in A.items():
        a=np.load(f'{K}gp/flat/{s}_L4.npz')['sl'].astype(np.float32);W0=a.shape[2];H,W=a.shape[1]//2*2,W0//2*2;a=a[:,:H,:W].reshape(9,H//2,2,W//2,2).mean((2,4));a,v=prep(a);j=f*W0*.0384+OFF[s];t=torch.as_tensor(a)
        ys=range(0,v.shape[0]-PH,65);xs=np.arange(PW//2,v.shape[1]-PW//2,26);S=np.full((len(ys),len(xs)),np.nan);B=[(i,k,y,x) for i,y in enumerate(ys) for k,x in enumerate(xs) if v[y:y+PH:8,x-PW//2:x+PW//2:8].mean()>=.98]
        with torch.no_grad():
            for q in range(0,len(B),128):
                b=B[q:q+128];l=sum(n(norm(torch.stack([t[:,y:y+PH,c-PW//2:c+PW//2] for _,_,y,c in b]).to(dev)))[:,0] for n in N).cpu().numpy()
                for (i,k,_,_),z in zip(b,l):S[i,k]=z
        c=np.nanmedian(S,0);d=abs(xs*px-j);ok=np.isfinite(c);P=ok&(d<8);Q=ok&(d>25)
        if ok.any():cc=np.where(ok,c,-1e9);print('LOC',s,json.dumps(dict(err_mm=round(float(xs[np.argmax(cc)]*px-j),1),width_mm=round(float((xs[ok].max()-xs[ok].min())*px),1))),flush=True)
        R.append(roc_auc_score(np.r_[np.ones(P.sum()),np.zeros(Q.sum())],np.r_[c[P],c[Q]]) if P.any() and Q.any() else np.nan)
    print('GPAUC',pre,json.dumps(dict(mean=round(float(np.nanmean(R)),3),folds=[round(float(x),3) for x in R])),flush=True)
elif md=='test':
    from g3c_fn import cnt
    sd,hi=sys.argv[2],float(sys.argv[3]);a,V,U,DN=prof(sd);t=a<hi;n=int(round(hi/150));pk=nms(a[t],V[t],n)
    rng=np.random.default_rng(1);ob=cnt(pk,157.5,S_,TH,.175);nl=np.array([cnt(np.sort(pk+rng.uniform(-85,85,len(pk))),157.5,S_,TH,.175) for _ in range(5000)])
    r=dict(sd=sd,hi=hi,peaks=len(pk),pairs=ob,null=round(float(nl.mean()),2),sd_null=round(float(nl.std()),2),excess=round(ob-float(nl.mean()),2),p=((nl>=ob).sum()+1)/5001)
    print('TEST',json.dumps(r),flush=True)
