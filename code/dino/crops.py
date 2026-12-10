"""D1 crops: 128^3 of the 9.6 um level (zarr /2) centred on each registered tag. Usage: crops.py SCROLL [max]. Writes d1/crops/<idx>.npy (uint8), d1/crops_<scroll>.log."""
import sys,os,json,re,time,collections,numpy as np,urllib.request,concurrent.futures as cf
URL={'0139':'https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0139/volumes/20260102150214-2.399um-0.2m-78keV-masked.zarr/2',
     '0332':'https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0332/volumes/20251211183505-2.399um-0.2m-78keV-masked.zarr/2',
     '1451':'https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1451/volumes/20260319101107-2.399um-0.2m-78keV-masked.zarr/2'}
D='D:/Kollesis/d1/';E=json.load(open('D:/Kollesis/data/ends3.json'))
def post(e):
    m=re.search(r'_(\d{8})T',e['f']);return bool(m) and m.group(1)>='20260924'
def items(sc):return [i for i,e in enumerate(E) if e['scroll']==sc and e['hv']=='H' and e['kind'] in('kol','break','end') and post(e)]
def get(url,k):
    for t in range(8):
        try:
            with urllib.request.urlopen(f'{url}/{k[0]}/{k[1]}/{k[2]}',timeout=120) as r:b=r.read()
            return np.frombuffer(b,np.uint8).reshape(128,128,128)
        except urllib.error.HTTPError as e:
            if e.code in(403,404):return None
        except Exception:time.sleep(2+3*t)
    return 'FAIL'
if __name__=='__main__':
    sc=sys.argv[1];mx=int(sys.argv[2]) if len(sys.argv)>2 else None;url=URL[sc];CD=D+('crops332/' if sc=='0332' else 'crops/');os.makedirs(CD,exist_ok=True)
    meta=json.loads(urllib.request.urlopen(url+'/.zarray',timeout=60).read());assert meta['compressor'] is None and meta['chunks']==[128,128,128],meta
    sh=np.array(meta['shape']);I=items(sc)
    C={i:np.array([E[i]['pos'][2],E[i]['pos'][1],E[i]['pos'][0]])/4 for i in I}
    I=sorted(I,key=lambda i:tuple((C[i]//128).astype(int)))
    if mx:I=I[:mx]
    log=open(D+f'crops_{sc}.log','a');cache=collections.OrderedDict();t0=time.time();nb=0;fails=0
    for n,i in enumerate(I):
        fn=CD+f'{i}.npy'
        if os.path.exists(fn):continue
        lo=np.rint(C[i]).astype(int)-64;ks=[(a,b,c) for a in range(lo[0]//128,(lo[0]+127)//128+1) for b in range(lo[1]//128,(lo[1]+127)//128+1) for c in range(lo[2]//128,(lo[2]+127)//128+1)]
        need=[k for k in ks if k not in cache]
        with cf.ThreadPoolExecutor(8) as ex:
            for k,a in zip(need,ex.map(lambda k:get(url,k),need)):cache[k]=a;nb+=0 if a is None or isinstance(a,str) else a.nbytes
        out=np.zeros((128,128,128),np.uint8);bad=False
        for k in ks:
            cache.move_to_end(k);a=cache[k]
            if isinstance(a,str):bad=True;continue
            if a is None:continue
            o=np.array(k)*128;s0=np.maximum(lo,o);s1=np.minimum(lo+128,o+128)
            if (s1<=s0).any():continue
            out[tuple(slice(x-l,y-l) for x,y,l in zip(s0,s1,lo))]=a[tuple(slice(x-p,y-p) for x,y,p in zip(s0,s1,o))]
        while len(cache)>500:cache.popitem(last=False)
        if bad:fails+=1;log.write(f'FAIL {i}\n');log.flush();continue
        np.save(fn,out)
        if n%10==0:log.write(f'{time.strftime("%H:%M:%S")} {n+1}/{len(I)} MB {nb>>20} s {time.time()-t0:.0f}\n');log.flush()
    log.write(f'DONE {sc} n {len(I)} fails {fails} MB {nb>>20} s {time.time()-t0:.0f}\n');log.flush()
