"""SEALED 0332 surfaces (only after a dev pass; registered then): identical to x2batch.py (HZ=208, half=1600) for x332/items.json -> x332/s/."""
import sys,json,os,time,traceback,numpy as np;sys.path.insert(0,'D:/Kollesis/tools');os.environ['CUDA_VISIBLE_DEVICES']='-1'
import x2one
x2one.URL['0332']='https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0332/volumes/20251211183505-2.399um-0.2m-78keV-masked.zarr/2'
w,n=int(sys.argv[1]),int(sys.argv[2]);E=json.load(open('D:/Kollesis/data/ends3.json'));I=json.load(open('D:/Kollesis/x332/items.json'));os.makedirs('D:/Kollesis/x332/s',exist_ok=True)
for t,i in enumerate(I):
    if t%n!=w:continue
    o=f'D:/Kollesis/x332/s/{i:05d}.npz'
    if os.path.exists(o):continue
    t0=time.time()
    try:
        S,G,Z,ci,z0,nb,src=x2one.run(E[i],HZ=208,half=1600);np.savez_compressed(o,S=S.astype(np.float16),G=G.astype(np.float32),Z=Z,ci=ci,air=70.0,kind=E[i]['kind'],scroll=E[i]['scroll'])
        print(time.strftime('%H:%M'),i,S.shape,round(time.time()-t0),flush=True)  # kind deliberately not printed
    except Exception:print('FAIL',i,traceback.format_exc()[-300:],flush=True)
print('DONE',w,flush=True);open(f'D:/Kollesis/x332/done{w}','w').write('1')
