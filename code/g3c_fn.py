import numpy as np
def cnt(a,L,s,th,w=.03):
    t=np.interp(a,s,th);i,j=np.triu_indices(len(a),1);d=abs(a[j]-a[i]);g=abs((t[j]-t[i]+np.pi)%(2*np.pi)-np.pi)>np.deg2rad(15);return int(((d>=L*(1-w))&(d<=L*(1+w))&g).sum())
