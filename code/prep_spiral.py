"""Paris 4 spiral segments: 9 depth slabs at L5 (.0768 mm) -> $KOL_DATA/k2/{seg}.npy (9,H,W)"""
import sys,numpy as np,os,time;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)));import vsamp,concurrent.futures as cf
B='https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHercParis4/segments/%s/surface-volumes/2.4um-0.22m-78keV-volume-20260411134726.zarr/5'
O=''+os.environ.get('KOL_DATA','data')+'/k2';os.makedirs(O,exist_ok=True)
import re,urllib.request as ur;L=sorted(set(re.findall(r'segments/(20260701[^/<]+)/',ur.urlopen('https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/?list-type=2&prefix=PHercParis4/segments/20260701&delimiter=/').read().decode())))[::-1]
for s in L:
    f=f'{O}/{s}.npy'
    if os.path.exists(f):continue
    U=B%s;m=vsamp.open_(U);D,H,W=m['shape'];c=m['chunks'];print(s,m['shape'],c,flush=True);assert c[0]==D==109
    sl=np.zeros((9,H,W),np.uint8);ms=0;t=time.time()
    def job(k):return k,vsamp.get(U,(0,)+k,m)
    with cf.ThreadPoolExecutor(24) as ex:
        for (r,q),a in ex.map(job,[(r,q) for r in range((H+127)//128) for q in range((W+127)//128)]):
            if a is None:ms+=1;continue
            ro=slice(r*128,min(H,r*128+128));co=slice(q*128,min(W,q*128+128));a=a[:,:ro.stop-ro.start,:co.stop-co.start]
            for z in range(9):sl[z,ro,co]=a[12*z:12*z+12].mean(0).round()
    np.save(f,sl);print('  done',ms,'missing',round(time.time()-t),'s',flush=True)
print('ALL DONE')
