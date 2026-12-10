"""D1 crop-statistics baseline (registered): [papyrus fraction > 70, mean, std, q10, q50, q90] per crop -> d1/base.npz, same order as feats.npz."""
import numpy as np
d=np.load('D:/Kollesis/d1/feats.npz');F=[]
for i in d['idx']:
    x=np.load(f'D:/Kollesis/d1/crops/{i}.npy').astype(np.float32);F.append([(x>70).mean(),x.mean(),x.std(),*np.percentile(x,[10,50,90])])
np.savez('D:/Kollesis/d1/base.npz',idx=d['idx'],F=np.array(F));print('base',len(F))
