"""X2 batch: build own surfaces (+-2 mm z, fibre row +-15 mm) for the frozen item list x2/items.json; worker w of n."""
import sys,json,os,time,traceback,numpy as np;sys.path.insert(0,'D:/Kollesis/tools');os.environ['CUDA_VISIBLE_DEVICES']='-1'
from x2one import run
w,n=int(sys.argv[1]),int(sys.argv[2]);E=json.load(open('D:/Kollesis/data/ends3.json'));I=json.load(open('D:/Kollesis/x2/items.json'))
for t,i in enumerate(I):
    if t%n!=w:continue
    o=f'D:/Kollesis/x2/s/{i:05d}.npz'
    if os.path.exists(o):continue
    t0=time.time()
    try:
        S,G,Z,ci,z0,nb,src=run(E[i],HZ=208,half=1600);np.savez_compressed(o,S=S.astype(np.float16),G=G.astype(np.float32),Z=Z,ci=ci,air=70.0,kind=E[i]['kind'],scroll=E[i]['scroll'])
        print(time.strftime('%H:%M'),i,E[i]['scroll'],E[i]['kind'],S.shape,round(time.time()-t0),flush=True)
    except Exception:print('FAIL',i,traceback.format_exc()[-300:],flush=True)
print('DONE',w,flush=True);open(f'D:/Kollesis/x2/done{w}','w').write('1')
