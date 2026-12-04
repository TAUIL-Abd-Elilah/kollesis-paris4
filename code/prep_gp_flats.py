import sys,numpy as np,os;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)));import vsamp,concurrent.futures as cf
base,lev=sys.argv[1],sys.argv[2];O=''+os.environ.get('KOL_DATA','data')+'/gp/flat';os.makedirs(O,exist_ok=True)
for s in sys.argv[3:]:
    f=f'{O}/{s}_L{lev}.npz'
    if os.path.exists(f):continue
    U=base.replace('SEG',s)+'/'+lev;m=vsamp.open_(U);D,H,W=m['shape'];c=m['chunks'];assert c[0]==D
    mx=np.zeros((H,W),np.uint8);mn=np.zeros((H,W),np.float32);sl=np.zeros((9,H,W),np.uint8);ms=0
    def job(k):return k,vsamp.get(U,(0,)+k,m)
    with cf.ThreadPoolExecutor(32) as ex:
        for (r,q),a in ex.map(job,[(r,q) for r in range((H+127)//128) for q in range((W+127)//128)]):
            if a is None:ms+=1;continue
            ro=slice(r*128,min(H,r*128+128));co=slice(q*128,min(W,q*128+128));a=a[:,:ro.stop-ro.start,:co.stop-co.start]
            mx[ro,co]=a[36:73].max(0);mn[ro,co]=a[30:79].mean(0)
            for z in range(9):sl[z,ro,co]=a[12*z:12*z+12].mean(0)
    np.savez(f,mx=mx,mn=mn.astype(np.uint8),sl=sl);print(s,H,W,'missing',ms,flush=True)
print('ALL DONE')
