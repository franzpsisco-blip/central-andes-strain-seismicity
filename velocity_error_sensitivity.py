"""Scenario stress test, not calibrated error propagation. Adds spatially correlated
velocity perturbations to archived tensors using masked Gaussian local affine slopes.
Nominal perturbation SDs are the archived TEST RMSE; these are not known noise SDs.
"""
from pathlib import Path
import argparse
import numpy as np, pandas as pd, rasterio
from scipy.ndimage import gaussian_filter
from andes_final_analysis import find, matched, SOURCES, SCALES, ranks

def run(root,out,draws=20):
    g=pd.read_csv(find(root,'native_geodetic.csv.gz'));e=pd.read_csv(find(root,'native_events.csv.gz'),low_memory=False)
    e=e[e.source.isin(SOURCES)&e.depth.between(0,700,inclusive='left')&e['class'].isin(['upper_plate','interface','intraslab','unclassified'])]
    g['sector']=np.floor(-g.lat).astype(int);g['slabbin']=np.floor(g.slab/25).astype(int)
    with rasterio.open(find(root,'VE_V15*.tif')) as d: E=d.read(1,masked=True).astype(float).filled(np.nan);tr=d.transform
    with rasterio.open(find(root,'VN_V15*.tif')) as d:N=d.read(1,masked=True).astype(float).filled(np.nan)
    mask=np.isfinite(E+N);w=mask.astype(float);idx=g.pixel.to_numpy(int);dy=abs(tr.e)*111.132;dx=abs(tr.a)*111.320*np.cos(np.deg2rad(-21));shape=E.shape
    tensors={}
    for k in SCALES:
        arr=[]
        for c in ['EXX','EYY','EXY']:
            with rasterio.open(find(root,f'V15_STRAIN_{c}_{k}KM*.tif')) as d:arr.append(d.read(1,masked=True).astype(float).filled(np.nan).ravel()[idx])
        a,b,c=arr;np.testing.assert_allclose(np.sqrt(a*a+b*b+2*c*c),g[f'norm{k}'],rtol=1e-5,atol=1e-5);tensors[k]=arr
    def filt(a,s,order=(0,0)):return gaussian_filter(a,sigma=s,order=order,mode='constant',cval=0,truncate=4)
    # Local affine regression moments in pixel coordinates (row increases south).
    moments={}
    for k in SCALES:
        s=(k/dy,k/dx);sy,sx=s;W=filt(w,s);Wsafe=np.maximum(W,1e-12)
        X=sx*sx*filt(w,s,(0,1));Y=sy*sy*filt(w,s,(1,0));XX=sx**4*filt(w,s,(0,2))+sx*sx*W;YY=sy**4*filt(w,s,(2,0))+sy*sy*W;XY=sx*sx*sy*sy*filt(w,s,(1,1));mx=X/Wsafe;my=Y/Wsafe
        A=XX-X*mx;B=XY-X*my;C=YY-Y*my;D=A*C-B*B
        valid=(D.ravel()[idx]>1e-10);assert valid.all()
        moments[k]=(s,mx,my,A,B,C,D)
    def grad(v,k):
        s,mx,my,A,B,C,D=moments[k];sy,sx=s;V=filt(v*w,s);vx=sx*sx*filt(v*w,s,(0,1))-mx*V;vy=sy*sy*filt(v*w,s,(1,0))-my*V
        # 1 mm/km = 1000 nstrain; y north is negative row direction
        ai=A.ravel()[idx];bi=B.ravel()[idx];ci=C.ravel()[idx];di=D.ravel()[idx];xi=vx.ravel()[idx];yi=vy.ravel()[idx]
        return (ci*xi-bi*yi)/di/dx*1000, -(ai*yi-bi*xi)/di/dy*1000
    # Recompute footprint ranks for the same selected pixels and fixed geographic matching.
    groups={};gi=g.set_index('pixel');gidx=pd.Series(np.arange(len(g)),index=g.pixel)
    for s in SOURCES:
        z=matched(g,e[e.source.eq(s)],-69.5,-68.25);z=z[z.band.eq('transition')];groups[s]=[(gidx.loc[q.pixel].to_numpy(),q.upper.to_numpy(bool),q.area.to_numpy()) for _,q in z.groupby(['sector','slabbin'])]
    gn=pd.read_csv(out/'gnss_signed_metrics.csv');rm=gn.query("model=='V12' and split=='TEST'").set_index('component').rmse
    rng=np.random.default_rng(20261214);rows=[]
    for L in [10,30]:
        for it in range(draws):
            fields=[]
            for c in ['VE','VN']:
                v=gaussian_filter(rng.normal(size=shape),sigma=(L/dy/np.sqrt(2),L/dx/np.sqrt(2)),mode='reflect');v=(v-v[mask].mean())/v[mask].std()*rm[c];fields.append(v)
            for k in SCALES:
                exx,exy=grad(fields[0],k);eyx,eyy=grad(fields[1],k);a,b,c=tensors[k];v=np.sqrt((a+exx)**2+(b+eyy)**2+2*(c+.5*(exy+eyx))**2)
                for s in SOURCES:
                    vals=np.concatenate([100*ranks(v[ii],w)[upper] for ii,upper,w in groups[s] if upper.any()]);rows.append(dict(correlation_length_km=L,draw=it,source=s,scale=k,mean_percentile=vals.mean(),n=len(vals)))
        print('Scenario',L,'km complete',flush=True)
    r=pd.DataFrame(rows);r.to_csv(out/'velocity_error_scenarios.csv',index=False)
    r.groupby(['source','correlation_length_km','scale']).mean_percentile.agg(median='median',p05=lambda x:x.quantile(.05),p95=lambda x:x.quantile(.95),min='min',max='max').reset_index().to_csv(out/'velocity_error_scenario_summary.csv',index=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--draws',type=int,default=20);a=p.parse_args();run(a.root,a.out,a.draws)
