"""Horizontal CT slice crops (L3, 19.2 um) at 3 heights of each 3D line. zcrop.py pts3d.json outdir [mm=16] [level=3]"""
import sys,os,json,numpy as np,urllib.request,concurrent.futures as cf
from PIL import Image,ImageDraw
V='https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr/'
src,od=sys.argv[1],sys.argv[2];mm=float(sys.argv[3]) if len(sys.argv)>3 else 16;lev=int(sys.argv[4]) if len(sys.argv)>4 else 3
os.makedirs(od,exist_ok=True);sc=2**(lev-2);vx=.0024*2**lev;half=int(mm/2/vx)
def get(u):
    for t in range(5):
        try:
            with urllib.request.urlopen(u,timeout=60) as r:return r.read()
        except urllib.error.HTTPError as e:
            if e.code in(403,404):return None
        except Exception:pass
CACHE={}
def chunk(k):
    if k not in CACHE:
        b=get(V+f'{lev}/{k[0]}/{k[1]}/{k[2]}');CACHE[k]=None if b is None else np.frombuffer(b,np.uint8).reshape(128,128,128)
    return CACHE[k]
for name,c in json.load(open(src))['collections'].items():
    P=np.array([p['p'] for p in sorted(c['points'].values(),key=lambda p:p['p'][2])]);panels=[]
    for f in(.3,.5,.7):
        x,y,z=P[int(f*(len(P)-1))]/sc;x,y,z=int(x),int(y),int(z);img=np.zeros((2*half,2*half),np.uint8)
        ks=[(z//128,r,q) for r in range((y-half)//128,(y+half)//128+1) for q in range((x-half)//128,(x+half)//128+1)]
        with cf.ThreadPoolExecutor(16) as ex:res=dict(zip(ks,ex.map(chunk,ks)))
        for (kz,r,q),a in res.items():
            if a is None:continue
            sl=a[z-kz*128];y0,x0=r*128-(y-half),q*128-(x-half)
            ys,xs=slice(max(0,y0),min(2*half,y0+128)),slice(max(0,x0),min(2*half,x0+128))
            img[ys,xs]=sl[ys.start-y0:ys.stop-y0,xs.start-x0:xs.stop-x0]
        im=Image.fromarray(img).convert('RGB');d=ImageDraw.Draw(im);h=half
        d.line([(h-30,h),(h-12,h)],fill=(255,0,0),width=2);d.line([(h+12,h),(h+30,h)],fill=(255,0,0),width=2)
        d.line([(h,h-30),(h,h-12)],fill=(255,0,0),width=2);d.line([(h,h+12),(h,h+30)],fill=(255,0,0),width=2)
        panels.append(im)
    W=sum(p.width for p in panels)+20;M=Image.new('RGB',(W,panels[0].height),(255,255,255));x0=0
    for p in panels:M.paste(p,(x0,0));x0+=p.width+10
    M.save(f'{od}/{name.replace("kollesis_","")}.png');print(name,flush=True);CACHE.clear()
