"""X2 scoring: frozen ball_m0-4 on own surfaces D:/Kollesis/x2/s/*.npz (S 9xHxW float, ci = tag col in 76.8um px*8 units).
Per surface: logits of tiles (PH x PW) at x = every 13 px across, y centred; tag logit = tile centred on the tag column.
Masked pixels (centre slab air) are -9 like GP masks; tile valid fraction recorded."""
import sys,glob,os,json,numpy as np,torch,torch.nn as nn;dev='cuda' if torch.cuda.is_available() else 'cpu';PW,PH=392,130
def blk(i,o):return nn.Sequential(nn.Conv2d(i,o,3,stride=2,padding=1),nn.GroupNorm(8,o),nn.GELU(),nn.Conv2d(o,o,3,padding=1),nn.GroupNorm(8,o),nn.GELU())
def net():return nn.Sequential(blk(9,24),blk(24,48),blk(48,48),blk(48,48),nn.AdaptiveAvgPool2d((1,5)),nn.Flatten(),nn.Dropout(.5),nn.Linear(240,1))
N=[]
for k in range(5):n=net().to(dev);n.load_state_dict(torch.load(f'C:/VesuviusTemp/kol/x1/ball_m{k}.pt',map_location=dev));n.eval();N.append(n)
def score(S,air,ci):
    a=S.astype(np.float32);v=(a[4]>air);m=a[:,v].mean(1)[:,None,None];sd=a[:,v].std(1)[:,None,None];a=np.where(v[None],(a-m)/sd,-9).astype(np.float32)
    a=np.pad(a,((0,0),(0,max(0,PH-a.shape[1])),(PW//2,PW//2)),constant_values=-9);_,H,W=a.shape;y=(H-PH)//2;t=torch.as_tensor(a)
    xs=[ci+PW//2]+list(range(PW//2,W-PW//2+1,13))  # first = tile centred on the tag
    x=torch.stack([t[:,y:y+PH,c-PW//2:c+PW//2] for c in xs]).to(dev);g=x>-8;vf=g[:,4].float().mean((1,2)).cpu().numpy()
    with torch.no_grad():
        n_=g.sum((2,3),keepdim=True).clamp(min=1);mu=(x*g).sum((2,3),keepdim=True)/n_;sd_=(((x-mu)*g)**2).sum((2,3),keepdim=True).div(n_).sqrt();x=torch.where(g,(x-mu)/(sd_+.1),torch.zeros_like(x))
        l=sum(n(x)[:,0] for n in N).cpu().numpy()
    return np.array(xs),l,vf
def f0(S,air,ci):  # face cue at the tag: mean(slabs0-2)-mean(slabs3-5) over valid px within +-4 mm (52 px), z-scored vs the whole surface
    a=S.astype(np.float32);v=a[4]>air;F=a[:3].mean(0)-a[3:6].mean(0);w=np.zeros_like(v);w[:,max(0,ci-52):ci+52]=True
    return (F[v&w].mean()-F[v].mean())/(F[v].std()+1e-6) if (v&w).sum()>50 else np.nan
if __name__=='__main__':
    out={}
    for f in sorted(glob.glob('D:/Kollesis/x2/s/*.npz')):
        d=np.load(f);S_=d['S'].astype(np.float32);c_=int(d['ci'])//8;xs,l1,vf=score(S_,float(d['air']),c_);_,l2,_=score(S_[::-1].copy(),float(d['air']),c_);l=np.maximum(l1,l2);out[os.path.basename(f)[:-4]]=dict(kind=str(d['kind']),scroll=str(d['scroll']),l=l.tolist(),l1=l1.tolist(),l2=l2.tolist(),vf=vf.tolist(),F0=float(f0(d['S'],float(d['air']),int(d['ci'])//8)))
    json.dump(out,open('D:/Kollesis/x2/scores.json','w'));print('SCORED',len(out))
