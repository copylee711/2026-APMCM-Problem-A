import numpy as np
a=np.load("stats.npy")
lon,lat,pos=a[:,1],a[:,2],a[:,3]
w=256*8.333e-5
# clusters by lon gaps
order=np.argsort(lon); gaps=np.diff(lon[order]); 
cut=np.where(gaps>0.2)[0]
groups=np.split(order,cut+1)
for g in groups: print("cluster lon %.2f-%.2f lat %.2f-%.2f n=%d pos=%.3f ids %d..%d"%(lon[g].min(),lon[g].max(),lat[g].min(),lat[g].max(),len(g),pos[g].mean(),a[g,0].min(),a[g,0].max()))
# overlap between tiles
from itertools import combinations
c=0
for i in range(len(a)):
    d=np.maximum(abs(lon-lon[i]),abs(lat-lat[i])); d[i]=9
    c+= (d<w*0.99).any()
print("tiles overlapping another tile:",c)
# id order vs location correlation
print("corr(id,lon)",np.corrcoef(a[:,0],lon)[0,1])
