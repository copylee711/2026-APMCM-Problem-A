import sys, glob, os, numpy as np, rasterio
root = sys.argv[1]
rows=[]
for i in range(1001,2001):
    p=os.path.join(root,"pre-disaster optical images",f"before_s2_{i}.TIF")
    s=os.path.join(root,"post-disaster SAR images",f"after_gf3_hh_{i}.TIF")
    l=os.path.join(root,"label information",f"label_{i}.tif")
    if not all(map(os.path.exists,[p,s,l])): print("missing",i); continue
    with rasterio.open(p) as d: o=d.read().astype(float); bo=d.bounds
    with rasterio.open(s) as d: sar=d.read(1).astype(float); bs=d.bounds
    with rasterio.open(l) as d: y=d.read(1); bl=d.bounds
    b,g,r,n=o
    ndwi=(g-n)/(g+n+1e-6)
    prew = ndwi>0
    pos=y.mean()
    rows.append((i,bo.left,bo.top,pos,prew.mean(), (prew&(y==1)).sum()/max(prew.sum(),1), (prew&(y==1)).sum()/max(y.sum(),1), sar[y==1].mean() if y.sum() else np.nan, sar[y==0].mean() if (y==0).sum() else np.nan, abs(bo.left-bs.left)+abs(bo.top-bs.top), abs(bo.left-bl.left)+abs(bo.top-bl.top), (sar==0).mean()))
a=np.array(rows)
np.save("stats.npy",a)
print("n",len(a))
print("lon range",a[:,1].min(),a[:,1].max(),"lat range",a[:,2].min(),a[:,2].max())
print("unique lon (rounded .1)",len(np.unique(np.round(a[:,1],1))),"lat",len(np.unique(np.round(a[:,2],1))))
pos=a[:,3]
print("label pos frac: mean %.3f median %.3f; zero %d; >0.5 %d; >0.9 %d"%(pos.mean(),np.median(pos),(pos==0).sum(),(pos>0.5).sum(),(pos>0.9).sum()))
print("quantiles",np.round(np.quantile(pos,[.1,.25,.5,.75,.9]),3))
print("pre-water(NDWI>0) frac mean %.3f"%a[:,4].mean())
print("P(label=1 | prewater) mean over tiles w/ prewater>1%%: %.3f"%np.nanmean(a[a[:,4]>0.01,5]))
print("share of label pixels that were prewater: mean %.3f"%np.nanmean(a[a[:,3]>0.01,6]))
print("SAR mean on label=1 %.1f vs label=0 %.1f"%(np.nanmean(a[:,7]),np.nanmean(a[:,8])))
print("max georef offset pre-sar",a[:,9].max()," pre-label",a[:,10].max())
print("SAR zero-pixel frac mean",a[:,11].mean(), "tiles with >5% zeros",(a[:,11]>0.05).sum())
