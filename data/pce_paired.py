"""Paired velocity perturbation and latitude sensitivity for the transition band.

From the unpacked supporting data directory: python pce_paired.py
Requires numpy, pandas and scipy. Input grids contain derived geodetic quantities.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

HERE = Path(__file__).resolve().parent

def slope_operator(mask, scale, spacing):
    """Precompute the weighted 2-D affine design for a north-up raster."""
    sy,sx=scale/spacing
    def gf(a,order=(0,0)):
        return gaussian_filter(a,(sy,sx),order=order,mode='constant',truncate=3.5)
    w=mask.astype(float); W=gf(w); W0=np.maximum(W,1e-9)
    x=sx*sx*gf(w,(0,1)); y=sy*sy*gf(w,(1,0))
    xx=sx**4*gf(w,(0,2))+sx*sx*W-x*x/W0
    yy=sy**4*gf(w,(2,0))+sy*sy*W-y*y/W0
    xy=(sx*sy)**2*gf(w,(1,1))-x*y/W0
    det=xx*yy-xy**2
    def slopes(v):
        v=np.where(mask,v,0.)
        avg=gf(v)/W0
        bx=sx*sx*gf(v,(0,1))-avg*x
        by=sy*sy*gf(v,(1,0))-avg*y
        with np.errstate(invalid='ignore',divide='ignore'):
            east=(bx*yy-by*xy)/det/spacing[1]
            north=-(by*xx-bx*xy)/det/spacing[0]
        return east,north
    return slopes

def ranks(norm, groups):
    totals={}
    for source, index, target, area in groups:
        v=norm[index]
        assert np.isfinite(v).all()
        order=np.argsort(v); vv=v[order]
        weights=area[order]; cs=np.r_[0.,np.cumsum(weights)]
        obs=v[target]; l=np.searchsorted(vv,obs,'left');r=np.searchsorted(vv,obs,'right')
        rank=50*(cs[l]+cs[r])/cs[-1]
        totals.setdefault(source,[]).extend(rank)
    return {s:np.mean(a) for s,a in totals.items()}

def run(folder):
    data=np.load(folder/'paired_grids.npz')
    mask=data['mask'];spacing=data['spacing_km']
    t={k:data['tensor'+str(k)] for k in (5,20)}
    sites=pd.read_csv(folder/'matched_reference.csv.gz')
    groups=[]
    for (source,sector,slab),g in sites.groupby(['source','sector','slab_bin']):
        if g.upper.any():
            groups.append((source,g.pixel.to_numpy(),g.upper.to_numpy(bool),g.area.to_numpy()))
    ops={k:slope_operator(mask,k,spacing) for k in t}
    def tensor_norm(xx,yy,xy):return np.sqrt(xx**2+yy**2+2*xy**2).ravel()
    original={k:ranks(tensor_norm(*t[k]),groups) for k in t}
    target={'CHILE_ESSD_2026':12.9690262,'ATACAMA_TEMP':-.02205707,'PERU_GJI_2026':5.80695352}
    for s,v in target.items():np.testing.assert_allclose(original[5][s]-original[20][s],v,atol=1e-4)
    rng=np.random.default_rng(20261214); rows=[]
    for length in (10,30):
        for sim in range(1,21):
            fields=[]
            for rms in (2.63,1.66):
                # Gaussian filtering of white noise: a kernel SD of L/sqrt(2)
                # produces a Gaussian autocorrelation with standard deviation L.
                z=gaussian_filter(rng.standard_normal(mask.shape),length/(np.sqrt(2)*spacing),mode='reflect')
                z-=z[mask].mean();z*=rms/np.sqrt(np.mean(z[mask]**2));fields.append(z)
            out={}
            for k,op in ops.items():
                ex,ey=op(fields[0]);nx,ny=op(fields[1])
                # mm/yr per km -> nanostrain/yr. Perturbation is local Cartesian.
                xx,yy,xy=t[k]
                out[k]=ranks(tensor_norm(xx+1000*ex,yy+1000*ny,xy+500*(nx+ey)),groups)
            for s in out[5]:
                rows.append([s,length,sim,out[5][s],out[20][s],out[5][s]-out[20][s]])
    df=pd.DataFrame(rows,columns=['source','correlation_km','realisation','percentile5','percentile20','delta_pp'])
    df.to_csv(folder/'paired_velocity_draws.csv',index=False)
    stats=df.groupby(['source','correlation_km']).delta_pp.agg(median='median',q05=lambda a:a.quantile(.05),q95=lambda a:a.quantile(.95),positive=lambda a:(a>0).sum())
    stats.to_csv(folder/'paired_velocity_summary.csv')
    print(stats.round(2),flush=True)

if __name__=='__main__':
    run(HERE)
