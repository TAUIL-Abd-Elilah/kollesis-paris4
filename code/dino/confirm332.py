"""D1 sealed 0332 confirmation (run ONLY if the primary passed). Probe on 0139+1451 (all), test on 0332 post-#1879 H tags. Bar AUC >= .65, p < .01."""
import sys,glob,os,json,numpy as np
sys.path.insert(0,'D:/Kollesis/d1')
assert 'PASS' in open('D:/Kollesis/d1/d1_result.txt').read().split('PRIMARY:')[1].split('\n')[0],'primary did not pass: 0332 stays sealed'
import torch;from embed import load,robust,feat
from an import probe,F,Y,mw,E
bb,_,_,_=load('cpu');fs=sorted(glob.glob('D:/Kollesis/d1/crops332/*.npy'));I=[int(os.path.basename(f)[:-4]) for f in fs]
X=np.array([feat(bb,robust(np.load(f)),'cpu') for f in fs]);y=np.array([E[i]['kind']=='kol' for i in I]).astype(int)
s=probe().fit(F,Y).decision_function(X);auc,p=mw(s,y)
r=f'0332 CONFIRM: AUC {auc:.3f} p {p:.4g} (kol {y.sum()} / ctrl {len(y)-y.sum()}) -> '+('PASS' if auc>=.65 and p<.01 else 'FAIL')
print(r);open('D:/Kollesis/d1/d1_confirm332.txt','w').write(r+'\n')
