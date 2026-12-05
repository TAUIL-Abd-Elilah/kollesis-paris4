"""Download the meshes used by the 3D tools (radial.py, gp3d.py, export3d.py) into $KOL_DATA:
- smesh/<seg>/{x,y,z}.tif : tifxyz_normalized meshes of the 28 spiral segments 20260701*-wAAA-BBB (L2 voxels, 0.192 mm/node, ~660 MB)
- gp/mesh/<seg>/{x,y,z}.tif : the 2.4 um meshes of the 7 GP segments (L0 voxels; ~510 MB)
Usage: python prep_meshes.py   (needs the spiral list from prep_spiral.py: $KOL_DATA/k2/*.npy)"""
import os,glob,urllib.request,concurrent.futures as cf
K=os.environ.get('KOL_DATA','data').rstrip('/')+'/';B='https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHercParis4/segments/'
GP=['20230929220926','20231005123336','20231007101619','20231210121321','20231012184424','20231022170901','20230702185753']
J=[]
for s in sorted(os.path.basename(f)[:-4] for f in glob.glob(K+'k2/*.npy')):
    for c in 'xyz':J.append((B+f'{s}/mesh/intermediate/tifxyz_normalized/{c}.tif',f'{K}smesh/{s}/{c}.tif'))
for s in GP:
    for c in 'xyz':J.append((B+f'{s}/mesh/{s}-on-20260411134726-2.4um.tifxyz/{c}.tif',f'{K}gp/mesh/{s}/{c}.tif'))
def get(j):
    u,f=j
    if os.path.exists(f) and os.path.getsize(f)>0:return
    os.makedirs(os.path.dirname(f),exist_ok=True)
    for a in range(5):
        try:urllib.request.urlretrieve(u,f+'.part');os.replace(f+'.part',f);print(f,flush=True);return
        except Exception as e:print('retry',u,e,flush=True)
with cf.ThreadPoolExecutor(8) as ex:list(ex.map(get,J))
print('DONE',len(J),'files')
