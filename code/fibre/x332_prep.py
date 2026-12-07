"""SEALED 0332 prep (6 Dec): draw items with the X2 rules (H fibres, trace >= 520 L2 vx in xy on both sides of the tag), seed 20261206:
all qualifying kol, up to 60 break and 60 end at random. Writes x332/items.json. No CT, no score: nothing is read from the scan."""
import json,numpy as np
E=json.load(open('D:/Kollesis/data/ends3.json'));FD='C:/VesuviusTemp/kol/fib/'
def sides(e):
    d=json.load(open(f"{FD}{e['scroll']}_fibers/{e['f']}"));L=np.array(d['line_points'])/4;p=np.array(e['pos'])/4
    s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(L[:,:2],axis=0),axis=1))];j=np.argmin(((L-p)**2).sum(1));return s[j],s[-1]-s[j]
q={k:[i for i,e in enumerate(E) if e['scroll']=='0332' and e['hv']=='H' and e['kind']==k and min(sides(e))>=520] for k in('kol','break','end')}
rng=np.random.default_rng(20261206);I=q['kol']+sorted(rng.choice(q['break'],min(60,len(q['break'])),replace=False).tolist())+sorted(rng.choice(q['end'],min(60,len(q['end'])),replace=False).tolist())
json.dump([int(i) for i in I],open('D:/Kollesis/x332/items.json','w'));print({k:len(v) for k,v in q.items()},'drawn',len(I))
