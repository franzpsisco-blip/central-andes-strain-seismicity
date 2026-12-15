"""Reproducible robustness study: use archived native tables + original GEM and GNSS.
No rates inferred; no pooled catalogues; no claim of independent GNSS validation.
"""
import argparse, json, warnings, hashlib
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pyproj import Transformer
import fiona, shapely
from shapely.geometry import shape
from shapely.ops import transform
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score, brier_score_loss

SOURCES=['PERU_GJI_2026','CHILE_ESSD_2026','ATACAMA_TEMP']; NAMES=dict(zip(SOURCES,['Peru','Chile','Atacama']))
SCALES=[5,10,20]; BANDS=['western','transition','interior']; SEED=20261214

def find(root,pat):
    hits=list(root.rglob(pat));
    if len(hits)!=1: raise ValueError(f'{pat}: expected one match, found {hits}')
    return hits[0]

def ranks(x,w):
    ix=np.argsort(x,kind='stable'); x=np.asarray(x)[ix]; w=np.asarray(w)[ix]
    _,st,cnt=np.unique(x,return_index=True,return_counts=True); mass=np.add.reduceat(w,st); rr=(np.cumsum(mass)-.5*mass)/mass.sum(); out=np.empty(len(x));out[ix]=np.repeat(rr,cnt);return out

def bands(lon,a=-69.5,b=-68.25): return np.select([lon<a,lon<b],BANDS[:2],default=BANDS[2])

def block_stats(q,value,block='block25'):
    v=q[[value,block]].dropna().groupby(block)[value].agg(['sum','count']); n=int(v['count'].sum()); k=len(v)
    if n<10 or k<3:return (n,k,np.nan,np.nan,np.nan,np.nan,np.nan)
    sums=v['sum'].to_numpy(); counts=v['count'].to_numpy(); mean=sums.sum()/n; loo=(sums.sum()-sums)/(n-counts)
    rng=np.random.default_rng(SEED);ix=rng.integers(k,size=(1999,k)); bs=sums[ix].sum(1)/counts[ix].sum(1);lo,hi=np.quantile(bs,[.025,.975]);return n,k,mean,loo.min(),loo.max(),lo,hi

def matched(g,e,a,b):
    """Area-weighted midranks recalculated under each boundary and threshold."""
    occ=e[['pixel','class']].drop_duplicates(); ids=occ.pixel.unique(); upper=set(occ.loc[occ['class'].eq('upper_plate'),'pixel']);
    z=g.copy();z['band']=bands(z.lon,a,b);z['occupied']=z.pixel.isin(ids);z['upper']=z.pixel.isin(upper)
    parts=[]
    for _,q in z.groupby(['band','sector','slabbin'],observed=True):
        o=q[q.occupied].copy()
        if len(q)<20 or len(o)<10:continue
        for k in SCALES:
            qrank=pd.Series(ranks(q[f'norm{k}'].to_numpy(),q.area.to_numpy()),index=q.index)
            o[f'native{k}']=qrank.loc[o.index].to_numpy()*100
            o[f'occupied{k}']=ranks(o[f'norm{k}'].to_numpy(),o.area.to_numpy())*100
        parts.append(o)
    return pd.concat(parts,ignore_index=True) if parts else pd.DataFrame()

def calc(root,out):
    out.mkdir(parents=True,exist_ok=True)
    g=pd.read_csv(find(root,'native_geodetic.csv.gz')); e=pd.read_csv(find(root,'native_events.csv.gz'),low_memory=False)
    assert len(g)==107320 and g.pixel.is_unique and g[['norm5','norm10','norm20','slab']].notna().all().all()
    # The same archived depth rule and catalogue classes; non-tectonic events excluded; Chilean unclassified pixels remain in the observed footprint.
    e=e[e.source.isin(SOURCES)&e.depth.between(0,700,inclusive='left')&e['class'].isin(['upper_plate','interface','intraslab','unclassified'])].copy()
    e=e[e.pixel.isin(g.pixel)].copy();e['mag']=pd.to_numeric(e.magnitude_reported,errors='coerce')
    g['sector']=np.floor(-g.lat).astype(int);g['slabbin']=np.floor(g.slab/25).astype(int)
    proj=Transformer.from_crs(4326,'+proj=laea +lat_0=-21 +lon_0=-69 +datum=WGS84 +units=m',always_xy=True)
    x,y=proj.transform(g.lon.to_numpy(),g.lat.to_numpy());g['xkm']=x/1000;g['ykm']=y/1000
    g['block25']=(np.floor(g.xkm/25).astype(int).astype(str)+'_'+np.floor(g.ykm/25).astype(int).astype(str));g['block50']=(np.floor(g.xkm/50).astype(int).astype(str)+'_'+np.floor(g.ykm/50).astype(int).astype(str))
    # True distance to line geometries, not to vertices. Source coordinates verified geographic.
    fault=find(root,'gem_active_faults.gpkg'); lines=[]
    with fiona.open(fault) as f:
        for feat in f.filter(bbox=(-77,-30,-61,-12)):
            if feat['geometry']:
                z=transform(proj.transform,shape(feat['geometry']));
                if not z.is_empty and z.is_valid:lines.append(z)
    assert lines
    pts=shapely.points(x,y);tree=shapely.STRtree(lines);ix,dist=tree.query_nearest(pts,all_matches=False,return_distance=True);g['fault_km']=np.nan;g.loc[ix[0],'fault_km']=dist/1000
    assert g.fault_km.notna().all()
    # Local trace tangent at the closest point, for a purely geometric orientation comparison.
    from pyproj import Geod
    inv=Transformer.from_crs(proj.target_crs,4326,always_xy=True); geod=Geod(ellps='WGS84')
    near_ix=ix[0][dist<=20000]; line_ix=ix[1][dist<=20000]; near_lines=np.asarray(lines,dtype=object)[line_ix]; positions=shapely.line_locate_point(near_lines,pts[near_ix]);lengths=shapely.length(near_lines)
    aa=shapely.line_interpolate_point(near_lines,np.maximum(0,positions-1000));bb=shapely.line_interpolate_point(near_lines,np.minimum(lengths,positions+1000));lo1,la1=inv.transform(shapely.get_x(aa),shapely.get_y(aa));lo2,la2=inv.transform(shapely.get_x(bb),shapely.get_y(bb));az,_,ds=geod.inv(lo1,la1,lo2,la2);strike=(90-az)%180;strike[ds<1]=np.nan
    g['fault_axis_east']=np.nan;g.loc[near_ix,'fault_axis_east']=strike
    for k in SCALES:g[f'angle{k}']=abs((g[f'axis{k}']-g.fault_axis_east+90)%180-90)
    g['band']=bands(g.lon);ar=[]
    for k in SCALES:
        for cut in [5,10,20]:
            for band,q in g[g.fault_km.le(cut)].groupby('band'):
                v=q.dropna(subset=[f'angle{k}']);n,nb,m,l,h,bl,bh=block_stats(v,f'angle{k}')
                ar.append(dict(scale=k,cutoff_km=cut,band=band,n=n,blocks=nb,mean_angle_deg=m,median_angle_deg=v[f'angle{k}'].median(),loo_low=l,loo_high=h,bootstrap_low=bl,bootstrap_high=bh))
    pd.DataFrame(ar).to_csv(out/'fault_axis_geometry.csv',index=False)
    g[['pixel','lon','lat','fault_km','fault_axis_east','angle5','angle10','angle20']].to_csv(out/'fault_distances.csv.gz',index=False,compression='gzip')
    gn=pd.read_csv(find(root,'GNSS_ALL_STATIONS_V46_V12_POINTWISE.csv')); rows=[]
    import rasterio
    for comp in ['VE','VN']:
        with rasterio.open(find(root,f'{comp}_V15*.tif')) as ds:
            vals=np.array([float(v[0]) if not np.ma.is_masked(v[0]) else np.nan for v in ds.sample(list(zip(gn.lon,gn.lat)),masked=True)])
        np.testing.assert_allclose(vals,gn[comp+'_V12'],rtol=1e-6,atol=1e-6)
        gn[comp+'_V15']=vals
    gn[[x for x in gn.columns if not x.startswith('VU_')]].to_csv(out/'gnss_verified_points.csv',index=False)
    for model in ['V12','V46']:
        for label,q in [('ALL',gn),*list(gn.groupby('split'))]:
            for c in ['VE','VN']:
                a=q[c+'_OBS'];b=q[c+'_'+model];ok=a.notna()&b.notna();a=a[ok];b=b[ok];r=b-a
                rows.append(dict(model=model,split=label,component=c,n=len(r),bias=r.mean(),mae=abs(r).mean(),rmse=np.sqrt((r*r).mean()),correlation=a.corr(b)))
    pd.DataFrame(rows).to_csv(out/'gnss_signed_metrics.csv',index=False)
    # Magnitude thresholds are sensitivity scenarios, NOT verified magnitude completeness.
    magrows=[]; threshold={}
    for s,q in e.groupby('source'):
        mag=q.mag.dropna(); edges=np.arange(np.floor(mag.min()*10)/10-.05,np.ceil(mag.max()*10)/10+.16,.1);h,edges=np.histogram(mag,edges); mc=round(float((edges[h.argmax()]+edges[h.argmax()+1])/2)+.2,1);threshold[s]=mc
        magrows.append(dict(source=s,n=len(q),known=len(mag),max_curvature_plus_02=mc,median=mag.median(),magnitude_types=';'.join(sorted(q.magnitude_type_reported.dropna().str.upper().unique()))))
    pd.DataFrame(magrows).to_csv(out/'magnitude_thresholds.csv',index=False)
    rankrows=[]; baseline={}; paired=[]; faultrows=[]; cv=[]; coeff=[]
    # Boundary shifts applied jointly, plus changes to each boundary separately.
    scenarios=[('base',-69.5,-68.25),*[(f'both_{d:+.2f}',-69.5+d,-68.25+d) for d in [-.5,-.25,.25,.5]],*[(f'west_{d:+.2f}',-69.5+d,-68.25) for d in [-.5,.5]],*[(f'east_{d:+.2f}',-69.5,-68.25+d) for d in [-.5,.5]]]
    for s in SOURCES:
        events=e[e.source.eq(s)]; print(s,flush=True)
        cases=[(label,a,b,'all',events) for label,a,b in scenarios]+[(f'magnitude_{d:+.1f}',-69.5,-68.25,f'ML >= {threshold[s]+d:.1f}',events[events.mag.ge(threshold[s]+d)]) for d in [0,.5,1.0]]
        for label,a,b,mag,q in cases:
            z=matched(g,q,a,b)
            if z.empty:continue
            if label=='base':baseline[s]=z
            for band in BANDS:
                u=z[z.band.eq(band)&z.upper].copy()
                for k in SCALES:
                    for ref in ['native','occupied']:
                        n,nb,m,l,h,bl,bh=block_stats(u,f'{ref}{k}')
                        rankrows.append(dict(source=s,scenario=label,west_boundary=a,east_boundary=b,magnitude_filter=mag,band=band,scale=k,reference=ref,n=n,blocks=nb,mean_percentile=m,loo_low=l,loo_high=h,bootstrap_low=bl,bootstrap_high=bh))
                if label=='base':
                    for k in [5,10]:
                        u['diff']=u[f'occupied{k}']-u['occupied20'];n,nb,m,l,h,bl,bh=block_stats(u,'diff');paired.append(dict(source=s,band=band,contrast=f'{k} minus 20 km',n=n,blocks=nb,mean_pp=m,loo_low=l,loo_high=h,bootstrap_low=bl,bootstrap_high=bh))
        # Fit on observed, classified-catalogue footprint only. Presence of upper plate vs other observed pixels, not rate.
        z=baseline[s].copy(); z['log_fault']=np.log1p(z.fault_km); z['log_slab']=np.log1p(z.slab)
        # Compare each strain scale independently; baseline includes smooth spatial terms and slab depth.
        z['lon2']=(z.lon+69)**2;z['lat2']=(z.lat+21)**2;z['lonlat']=(z.lon+69)*(z.lat+21)
        for k in SCALES:z[f'logstrain{k}']=np.log1p(z[f'norm{k}'])
        base=['lon','lat','lon2','lat2','lonlat','log_slab'];models={'M0':base,'M2_fault':base+['log_fault']}
        for k in SCALES:models[f'M1_strain{k}']=base+[f'logstrain{k}'];models[f'M3_strain{k}_fault']=base+[f'logstrain{k}','log_fault']
        for width in [50,100]:
            groups=np.floor(z.ykm/width).astype(int); nfold=min(5,groups.nunique()); splitter=GroupKFold(n_splits=nfold)
            for fold,(train,test) in enumerate(splitter.split(z,z.upper,groups)):
                # 25 km buffer in the north–south direction between held-out and training bands.
                testbands=np.unique(groups.iloc[test]); d=np.min(np.abs(z.ykm.iloc[train].to_numpy()[:,None]-(testbands[None,:]+.5)*width),axis=1); train=train[d>=width/2+25]
                ytr=z.upper.iloc[train].astype(int); yte=z.upper.iloc[test].astype(int)
                if ytr.nunique()<2 or yte.nunique()<2:continue
                for name,cols in models.items():
                    model=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=1000)); model.fit(z.iloc[train][cols],ytr);p=model.predict_proba(z.iloc[test][cols])[:,1]
                    cv.append(dict(source=s,block_width_km=width,fold=fold,model=name,n_train=len(train),n_test=len(test),upper_test=int(yte.sum()),auc=roc_auc_score(yte,p),log_loss=log_loss(yte,p,labels=[0,1]),brier=brier_score_loss(yte,p)))
        for name,cols in models.items():
            m=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=1000));m.fit(z[cols],z.upper.astype(int));
            for col,val in zip(cols,m[-1].coef_[0]):coeff.append(dict(source=s,model=name,predictor=col,standardized_log_odds=val,OR_per_SD=np.exp(val)))
        # Fault proximity: compare observed upper-plate pixels against catalogue footprint (same matched strata).
        for cutoff in [5,10,20]:
            z['near']=z.fault_km.le(cutoff);z['pnear']=z.groupby(['band','sector','slabbin'])['near'].transform('mean');z['fault_departure']=100*(z.near.astype(float)-z.pnear)
            for band in BANDS:
                u=z[z.upper&z.band.eq(band)];n,nb,m,l,h,bl,bh=block_stats(u,'fault_departure');faultrows.append(dict(source=s,band=band,cutoff_km=cutoff,n=n,blocks=nb,upper_near_pct=100*u.near.mean(),matched_reference_pct=100*u.pnear.mean(),informative_strata_pixels=int(((u.pnear>0)&(u.pnear<1)).sum()),departure_pp=m if ((u.pnear>0)&(u.pnear<1)).any() else np.nan,loo_low=l if ((u.pnear>0)&(u.pnear<1)).any() else np.nan,loo_high=h if ((u.pnear>0)&(u.pnear<1)).any() else np.nan,bootstrap_low=bl if ((u.pnear>0)&(u.pnear<1)).any() else np.nan,bootstrap_high=bh if ((u.pnear>0)&(u.pnear<1)).any() else np.nan))
    for name,rows in [('rank_robustness',rankrows),('paired_scale_contrasts',paired),('fault_proximity',faultrows),('spatial_cv',cv),('logistic_coefficients',coeff)]:pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False)
    scores=pd.DataFrame(cv); bas=scores[scores.model.eq('M0')][['source','block_width_km','fold','log_loss']].rename(columns={'log_loss':'baseline'}); scores=scores.merge(bas,on=['source','block_width_km','fold']); scores['gain']=scores.baseline-scores.log_loss
    scores.groupby(['source','block_width_km','model']).agg(folds=('fold','size'),mean_gain=('gain','mean'),min_gain=('gain','min'),max_gain=('gain','max'),auc=('auc','mean'),test_n=('n_test','sum')).reset_index().to_csv(out/'spatial_cv_summary.csv',index=False)
    # Geodetic near-fault contrast with same latitude, band and slab strata; only strata with >=10 near/far cells.
    g['band']=bands(g.lon); gr=[]
    for cut in [5,10,20]:
        for band,bb in g.groupby('band'):
            for k in SCALES:
                a=[]
                for _,q in bb.groupby(['sector','slabbin']):
                    near=q[q.fault_km.le(cut)]; far=q[q.fault_km.gt(cut)&q.fault_km.le(50)]
                    if min(len(near),len(far))>=10:a.append((np.median(near[f'norm{k}']),np.median(far[f'norm{k}']),len(near),len(far)))
                if a:
                    arr=np.asarray(a);gr.append(dict(band=band,cutoff_km=cut,scale=k,strata=len(arr),near_cells=int(arr[:,2].sum()),far_cells=int(arr[:,3].sum()),median_stratum_difference=float(np.median(arr[:,0]-arr[:,1])),median_stratum_ratio=float(np.median(arr[:,0]/np.maximum(arr[:,1],1e-9)))))
    pd.DataFrame(gr).to_csv(out/'geodetic_fault_contrasts.csv',index=False)
    # Record provenance and limits.
    (out/'analysis_metadata.json').write_text(json.dumps(dict(native_cells=len(g),records_from_three_catalogues=len(e),fault_lines=len(lines),gnss_rows=len(gn),gnss_sites=gn.site.nunique(),gnss_split_note='Original labels only; no independent inversion rerun',bootstrap='25 km LAEA block resampling; descriptive spatial sensitivity; no formal causal inference',cv='50/100 km latitude-band GroupKFold, 25 km buffer, conditional catalogue footprint; no event-rate model',magnitude='Maximum curvature + 0.2 and stricter ML thresholds; not certified completeness',uncertainty='No original LOS/look vectors or covariance matrices in input; cannot rerun independent GNSS inversion or propagate calibrated velocity uncertainty.'),indent=2))
    figures(out)

def figures(out):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
    palette=['#487F86','#AB735D','#776B91']
    def save(fig,name):
        for ext in ['png','pdf','svg']:fig.savefig(out/f'{name}.{ext}',dpi=400,bbox_inches='tight')
        plt.close(fig)
    r=pd.read_csv(out/'rank_robustness.csv');t=r.query("band=='transition' and reference=='occupied'");fig,axs=plt.subplots(1,3,figsize=(10,3.5),sharey=True,layout='constrained')
    for ax,s,c in zip(axs,SOURCES,palette):
        a=t[t.source.eq(s)];b=a[a.scenario.eq('base')].sort_values('scale');
        for label,q in a[~a.scenario.eq('base')].groupby('scenario'):
            q=q.sort_values('scale');ax.plot(q.scale,q.mean_percentile,color='#A4ACAA' if 'magnitude' not in label else '#C2A58C',alpha=.75,lw=.9)
        ax.errorbar(b.scale,b.mean_percentile,yerr=[(b.mean_percentile-b.bootstrap_low).clip(lower=0),(b.bootstrap_high-b.mean_percentile).clip(lower=0)],marker='o',color=c,lw=1.8,capsize=3);ax.axhline(50,c='#777777',ls='--',lw=.8);ax.set_title(NAMES[s]);ax.set_xticks(SCALES);ax.set_xlabel('Scale (km)')
    axs[0].set_ylabel('Mean strain percentile')
    from matplotlib.lines import Line2D
    axs[-1].legend(handles=[Line2D([],[],color='#A4ACAA',label='Boundary shifts'),Line2D([],[],color='#C2A58C',label='Magnitude thresholds'),Line2D([],[],color=palette[-1],marker='o',label='Original; block range')],frameon=False,fontsize=7,loc='best')
    save(fig,'F1_transition_sensitivity')
    f=pd.read_csv(out/'fault_proximity.csv');fig,axs=plt.subplots(1,3,figsize=(10,3.6),sharey=True,layout='constrained');
    for ax,s,c in zip(axs,SOURCES,palette):
        for band,mk,cc in zip(BANDS,['o','s','^'],palette):
            q=f[(f.source==s)&(f.band==band)].sort_values('cutoff_km');ax.plot(q.cutoff_km,q.departure_pp,marker=mk,color=cc,label=band.capitalize());ax.fill_between(q.cutoff_km.to_numpy(),q.loo_low.to_numpy(),q.loo_high.to_numpy(),color=cc,alpha=.10)
        ax.axhline(0,c='#888888',lw=.8);ax.set_title(NAMES[s]);ax.set_xticks([5,10,20]);ax.set_xlabel('Distance to mapped fault (km)')
    axs[0].set_ylabel('Upper-plate proximity departure (pp)');axs[-1].legend(frameon=False,fontsize=8);save(fig,'F2_fault_proximity')
    cv=pd.read_csv(out/'spatial_cv.csv');z=cv[cv.block_width_km.eq(50)].copy();base=z[z.model.eq('M0')][['source','fold','log_loss']].rename(columns={'log_loss':'baseline'});z=z.merge(base,on=['source','fold']);z['gain']=z.baseline-z.log_loss; models=['M1_strain5','M1_strain10','M1_strain20','M2_fault','M3_strain5_fault','M3_strain10_fault','M3_strain20_fault'];fig,axs=plt.subplots(1,3,figsize=(10,4),sharey=True,layout='constrained');
    for ax,s,c in zip(axs,SOURCES,palette):
        for i,m in enumerate(models):
            q=z[(z.source==s)&(z.model==m)].gain;ax.scatter(q,np.full(len(q),i),s=18,alpha=.55,color=c);ax.scatter(q.mean(),i,s=45,marker='D',color=c,edgecolor='white',zorder=3)
        ax.axvline(0,c='#888888',lw=.8);ax.set_title(NAMES[s]);ax.set_xlabel('Held-out log-loss gain')
    axs[0].set_yticks(range(len(models)),['Strain 5','Strain 10','Strain 20','Fault','Strain 5 + fault','Strain 10 + fault','Strain 20 + fault']);axs[0].invert_yaxis();save(fig,'F3_spatial_validation')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True,help='Folder containing extracted original input and archived native tables');p.add_argument('--out',type=Path,required=True);a=p.parse_args();calc(a.root,a.out)
