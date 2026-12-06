"""EYE1 builder (pre-registered + amended in NOTES). Prints NO truth. Writes blind2/img/<id>.png and blind2/KEY_do_not_open.json."""
import sys,json,numpy as np;sys.path.insert(0,'D:/Kollesis/tools')
from e1 import A
from PIL import Image,ImageDraw
O='C:/VesuviusTemp/kol/gp/flat/';B='D:/Kollesis/blind2/';px=.0384;WW=int(round(60/px));HH=int(round(50/px));M2=int(round(2/px))
rng=np.random.default_rng(1206);items=[];miss=[]
def ext(v):
    cv=v.mean(0)>=.30;idx=np.flatnonzero(cv);return idx[0]+M2,idx[-1]-M2,cv
for s,f in A.items():
    sl=np.load(O+s+'_L4.npz')['sl'];H,W=sl.shape[1:];y0=(H-HH)//2;sl=sl[:,y0:y0+HH];v=sl[4]>0;lo,hi,cv=ext(v);j=f*W
    ok=lambda x0:x0>=lo and x0+WW<=hi and cv[x0:x0+WW].all() and v[:,x0:x0+WW].mean()>=.5
    c=[x0 for x0 in range(int(j-50/px),int(j-10/px)+1) if ok(x0)]
    if c:items.append(dict(s=s,x0=int(rng.choice(c)),join=True,jc=float(j)))
    else:miss.append(s)
    g=int(15/px);cc=[x0 for x0 in range(0,W-WW) if ok(x0) and (x0+WW<=j-g or x0>=j+g)];got=[]
    rng.shuffle(cc)
    for x0 in cc:
        if len(got)<2 and all(abs(x0-y)>=WW for y in got):got.append(x0)
    for x0 in got:items.append(dict(s=s,x0=int(x0),join=False,jc=float(j)))
rng.shuffle(items);key=[]
def ct(a,v):
    lo,hi=np.percentile(a[v],[1,99]);return (np.clip((a-lo)/(hi-lo+1e-6),0,1)*255).astype(np.uint8)
for n,it in enumerate(items):
    sl=np.load(O+it['s']+'_L4.npz')['sl'];H=sl.shape[1];y0=(H-HH)//2;a=sl[:,y0:y0+HH,it['x0']:it['x0']+WW].astype(np.float32)
    a=a[:,:HH//2*2,:WW//2*2].reshape(9,HH//2,2,WW//2,2).mean((2,4));v=a[4]>0;C=a[3:6].mean(0);F=a[:3].mean(0)-a[3:6].mean(0)
    flr=bool(rng.random()<.5);fud=bool(rng.random()<.5)
    P=[ct(C,v),ct(F,v)];P=[np.where(v,p,0).astype(np.uint8) for p in P]
    if flr:P=[p[:,::-1] for p in P]
    if fud:P=[p[::-1] for p in P]
    h,w=P[0].shape;img=np.full((h+30,2*w+20),255,np.uint8);img[30:,:w]=P[0];img[30:,w+20:]=P[1];im=Image.fromarray(img);d=ImageDraw.Draw(im)
    for off in (0,w+20):
        for mm in range(0,61,5):
            x=off+int(mm/.0768);d.line([(x,30-(12 if mm%10==0 else 6)),(x,29)],fill=0)
            if mm%10==0:d.text((x+2,2),str(mm),fill=0)
    iid=f'w{n:02d}';im.save(B+'img/'+iid+'.png')
    jm=None
    if it['join']:jm=(it['jc']-it['x0'])*px;jm=60-jm if flr else jm
    key.append(dict(id=iid,s=it['s'],x0=it['x0'],flip_lr=flr,flip_ud=fud,join=it['join'],join_mm=jm))
json.dump(dict(key=key,missed_flats=miss),open(B+'KEY_do_not_open.json','w'))
print('windows',len(items),'join windows',sum(i['join'] for i in items),'missed flats',len(miss),'image size',im.size)
