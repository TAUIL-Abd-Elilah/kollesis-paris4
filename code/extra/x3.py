import glob,json,os,numpy as np,torch,torch.nn as nn;from scipy.stats import mannwhitneyu,norm
torch.set_num_threads(8);PW,PH=392,130
def blk(i,o):return nn.Sequential(nn.Conv2d(i,o,3,stride=2,padding=1),nn.GroupNorm(8,o),nn.GELU(),nn.Conv2d(o,o,3,padding=1),nn.GroupNorm(8,o),nn.GELU())
def net():return nn.Sequential(blk(9,24),blk(24,48),blk(48,48),blk(48,48),nn.AdaptiveAvgPool2d((1,5)),nn.Flatten(),nn.Dropout(.5),nn.Linear(240,1))
X={};
for f in sorted(glob.glob('D:/Kollesis/x2/s/*.npz')):
    d=np.load(f);a=d['S'].astype(np.float32);v=a[4]>70;m=a[:,v].mean(1)[:,None,None];sd=a[:,v].std(1)[:,None,None];a=np.where(v[None],(a-m)/sd,-9).astype(np.float32)
    a=np.pad(a,((0,0),(0,PH-a.shape[1]),(PW//2+60,PW//2+60)),constant_values=-9);c=int(d['ci'])//8+PW//2+60
    X[f]=(a,c,str(d['scroll']),float(d['kind']=='kol'),v.mean())
def tile(a,c,dx=0,rev=False,lr=False):
    t=a[:,:,c+dx-PW//2:c+dx+PW//2]
    if rev:t=t[::-1]
    if lr:t=t[:,:,::-1]
    return t
def nrm(x):g=x>-8;n_=g.sum((2,3),keepdim=True).clamp(min=1);mu=(x*g).sum((2,3),keepdim=True)/n_;sd=(((x-mu)*g)**2).sum((2,3),keepdim=True).div(n_).sqrt();return torch.where(g,(x-mu)/(sd+.1),torch.zeros_like(x))
def run(tr,te):
    A=[X[k] for k in X if X[k][2]==tr];B=[X[k] for k in X if X[k][2]==te];y=np.array([r[3] for r in A]);P=np.flatnonzero(y==1);Nn=np.flatnonzero(y==0);out=0
    for s in range(5):
        torch.manual_seed(s);rng=np.random.default_rng(s);n=net();opt=torch.optim.AdamW(n.parameters(),1e-3,weight_decay=1e-2);n.train()
        for it in range(400):
            idx=np.r_[rng.choice(P,16),rng.choice(Nn,16)];xb=torch.as_tensor(np.stack([tile(A[i][0],A[i][1],rng.integers(-52,53),rng.random()<.5,rng.random()<.5).copy() for i in idx]))
            l=nn.functional.binary_cross_entropy_with_logits(n(nrm(xb))[:,0],torch.as_tensor(y[idx],dtype=torch.float32));opt.zero_grad();l.backward();opt.step()
        n.eval()
        with torch.no_grad():
            z1=n(nrm(torch.as_tensor(np.stack([tile(r[0],r[1]).copy() for r in B]))))[:,0];z2=n(nrm(torch.as_tensor(np.stack([tile(r[0],r[1],rev=True).copy() for r in B]))))[:,0]
        out=out+torch.maximum(z1,z2).numpy()/5
    yt=np.array([r[3] for r in B]);u=mannwhitneyu(out[yt==1],out[yt==0],alternative='greater');a=u.statistic/(yt==1).sum()/(yt==0).sum()
    vf=np.array([r[4] for r in B]);uv=mannwhitneyu(vf[yt==1],vf[yt==0]);av=uv.statistic/(yt==1).sum()/(yt==0).sum()
    print(f'{tr}->{te} AUC {a:.3f} p {u.pvalue:.3g}  vf-only AUC {av:.3f}',flush=True);return a,u.pvalue
r=[run('0139','1451'),run('1451','0139')];z=(norm.isf(r[0][1])+norm.isf(r[1][1]))/np.sqrt(2);p=norm.sf(z)
print('PRIMARY',[round(x[0],3) for x in r],'Stouffer p',f'{p:.3g}','->','PASS' if min(x[0] for x in r)>=.65 and p<.01 else 'FAIL')
