"""Stage 3: actual native pixel sampling, original Atacama classes, conditional descriptive contrasts, cluster geometry diagnostics. Python 3.10+, pandas>=2, numpy, scipy, rasterio, pyproj. Run with --input extracted STAGE2 directory or zip. No catalog pooling or inference of slip."""
import argparse, hashlib, json, zipfile, tempfile
from pathlib import Path
import numpy as np, pandas as pd, rasterio as rio
from pyproj import Transformer, Geod
from scipy.spatial import cKDTree
from scipy.stats import rankdata
P=argparse.ArgumentParser();P.add_argument('--input',type=Path,required=True);P.add_argument('--out',type=Path,default=Path('ANDES_STAGE3_RESULTS')); A=P.parse_args(); O=A.out;O.mkdir(parents=True,exist_ok=True)
tmp=None
if A.input.is_file():
 tmp=tempfile.TemporaryDirectory(); R=Path(tmp.name)
 with zipfile.ZipFile(A.input) as z:
  for f in z.infolist():
   if not (R/f.filename).resolve().is_relative_to(R.resolve()): raise ValueError('Unsafe archive path')
  z.extractall(R)
else:R=A.input

def file(pat):
 a=list(R.rglob(pat));assert len(a)==1,(pat,a);return a[0]
manifest=json.loads(file('STAGE2_MANIFEST.json').read_text()); checks=[]
for d in manifest['entries']:
 if d.get('status')=='OK' and d.get('sha256') and d.get('archive_path'):
  p=R/d['archive_path']; actual=hashlib.sha256(p.read_bytes()).hexdigest();checks.append({'path':d['archive_path'],'verified':actual==d['sha256']})
pd.DataFrame(checks).to_csv(O/'integrity.csv',index=False);assert all(d['verified'] for d in checks)
with rio.open(file('VE_V15*.tif')) as ds: tr=ds.transform; shape=ds.shape; crs=ds.crs; E=ds.read(1,masked=True).astype(float).filled(np.nan)
def aligned(pat):
 with rio.open(file(pat)) as ds:
  assert ds.shape==shape and ds.transform.almost_equals(tr) and ds.crs==crs
  return ds.read(1,masked=True).astype(float).filled(np.nan)
N=aligned('VN_V15*.tif'); tensors={k:np.stack([aligned(f'V15_STRAIN_{s}_{k}KM*.tif') for s in ('EXX','EYY','EXY')]) for k in (5,10,20)}
base=np.isfinite(E+N)&np.isfinite(tensors[10]).all(0); I,J=np.indices(shape); LO=tr.c+(J+.5)*tr.a;LA=tr.f+(I+.5)*tr.e

def sample(pat,lo,la,slab=False):
 with rio.open(file(pat)) as ds:
  x=np.asarray(lo)%360 if slab else np.asarray(lo);y=np.asarray(la);r,c=rio.transform.rowcol(ds.transform,x,y);r=np.asarray(r);c=np.asarray(c);a=ds.read(1,masked=True).astype(float).filled(np.nan);valid=(r>=0)&(c>=0)&(r<a.shape[0])&(c<a.shape[1]);v=np.full(len(x),np.nan);v[valid]=a[r[valid],c[valid]];return v

def pixel(lo,la):
 r,c=rio.transform.rowcol(tr,np.asarray(lo),np.asarray(la));r=np.asarray(r);c=np.asarray(c);v=(r>=0)&(c>=0)&(r<shape[0])&(c<shape[1]);out=np.full(len(r),-1,int);out[v]=r[v]*shape[1]+c[v];v=out>=0;out[v&~base.ravel()[out.clip(0)]]=-1;return out

ids=np.flatnonzero(base);g=pd.DataFrame({'pixel':ids,'lon':LO.flat[ids],'lat':LA.flat[ids]});g['area']=np.cos(np.deg2rad(g.lat));g['slab']=-sample('sam_slab2_dep*.grd',g.lon,g.lat,True);g['slab_unc']=sample('sam_slab2_unc*.grd',g.lon,g.lat,True)
for k,t in tensors.items():
 x,y,s=t[:,base];h=(x+y)/2;d=np.hypot((x-y)/2,s);g[f'norm{k}']=np.sqrt(x*x+y*y+2*s*s);g[f'short{k}']=np.maximum(0,d-h);g[f'ext{k}']=np.maximum(0,d+h);g[f'shear{k}']=2*d;g[f'dilat{k}']=2*h;g[f'axis{k}']=(np.rad2deg(.5*np.arctan2(2*s,x-y))+90)%180 # angle east counterclockwise, min eigenvector
G=g.set_index('pixel');m=pd.read_csv(file('MASTER*.gz'),low_memory=False,dtype={'event_id_original':str});m['time']=pd.to_datetime(m.event_time_utc,utc=True,format='mixed');m['depth']=m.depth_reported_km.where(m.source.ne('CHILE_ESSD_2026'),-m.depth_reported_km);m['class']=m.regime_published.str.lower();m['pixel']=pixel(m.longitude,m.latitude)
# Join primary Atacama by stable ID, check coordinates and time before accepting.
t=pd.read_csv(file('catalog_temp.csv'),low_memory=False);t['time']=pd.to_datetime(t.time,format='mixed',utc=True);t['pixel']=pixel(t.longitude,t.latitude);t['source']='ATACAMA_TEMP';t['event_id_original']=t.idx.astype(str)
a=m[m.source.eq('ATACAMA_TEMP')];j=a.merge(t[['event_id_original','time','latitude','longitude','depth','class']],on='event_id_original',suffixes=('_master','_original'),validate='one_to_one');delta=(j.time_master-j.time_original).dt.total_seconds().abs();dxy=np.maximum(abs(j.latitude_master-j.latitude_original),abs(j.longitude_master-j.longitude_original));dz=abs(j.depth_master-j.depth_original);audit={'master_rows':len(a),'matched_ids':len(j),'time_mismatch_gt_1ms':int((delta>.001).sum()),'coord_mismatch_gt_1e-5_deg':int((dxy>1e-5).sum()),'depth_mismatch_gt_1e-3_km':int((dz>.001).sum()),'original_full':len(t),'original_omitted':int((~t.event_id_original.isin(a.event_id_original)).sum()),'original_omitted_on_native':int((~t.event_id_original.isin(a.event_id_original)&(t.pixel>=0)).sum())}; (O/'atacama_join.json').write_text(json.dumps(audit,indent=2));assert len(j)==len(a) and not any(audit[k] for k in ('time_mismatch_gt_1ms','coord_mismatch_gt_1e-5_deg','depth_mismatch_gt_1e-3_km'))
# The omitted original TEMP records do not intersect native support in the supplied data.
assert audit['original_omitted_on_native']==0, 'Reassess spatial master subset'
# PERM is separately inventoried, not pooled or classified by analogy with TEMP.
perm=pd.read_csv(file('catalog_perm.csv'),low_memory=False);perm['time']=pd.to_datetime(perm.time,utc=True,format='mixed');perm=perm[perm.time.dt.year.between(2018,2025)].copy();perm['pixel']=pixel(perm.longitude,perm.latitude);pd.DataFrame([dict(source='ATACAMA_PERM',period_records=len(perm),native=int((perm.pixel>=0).sum()),published_class_available='class' in perm.columns)]).to_csv(O/'permanent_catalogue_audit.csv',index=False)
t=t[t.event_id_original.isin(a.event_id_original)].copy();t['magnitude_reported']=t['ML'];t['magnitude_type_reported']='ML';t['class']=t['class'].replace({'upper_plate':'upper_plate'});m=m[~m.source.isin(['ATACAMA_TEMP','ATACAMA_PERM'])].copy();m['class']=m['class'].replace({'upper_plate':'upper_plate'});m['dedup_key']=m.event_id_original.fillna(m.time.astype(str)+'/'+m.latitude.astype(str)+'/'+m.longitude.astype(str)+'/'+m.depth.astype(str));m=m.drop_duplicates(['source','dedup_key']);m=pd.concat([m,t],ignore_index=True,sort=False)
o=pd.read_csv(file('Fig08_R36_OSC_All_Events_2018_2022.csv'));o['time']=pd.to_datetime(o.date+'T'+o.time,utc=True,format='mixed');o['depth']=o.depth_km;o['magnitude_reported']=o['magnitude'];o['magnitude_type_reported']=o['magnitude_type'];o['source']='OSC';o['class']='unclassified';o['pixel']=pixel(o.longitude,o.latitude);m=pd.concat([m,o],ignore_index=True,sort=False)
m=m[m.time.dt.year.between(2018,2025)].copy();m['native']=m.pixel>=0;m['slab']=-sample('sam_slab2_dep*.grd',m.longitude,m.latitude,True);m['slab_unc']=sample('sam_slab2_unc*.grd',m.longitude,m.latitude,True);m['slab_relative']=m.depth-m.slab
m['qc_atacama']=m.source.eq('ATACAMA_TEMP') & m.growclust_relocated.eq(True)& m.max_horizontal_uncertainty.le(5)&m.vertical_uncertainty.le(5)&m.azimuthal_gap.le(180)
m['upper_proxy']=m.depth.between(0,40)&(m.slab_relative < -m.slab_unc-10)&m.slab_unc.ge(0)
counts=m.groupby(['source','class'],dropna=False).agg(records=('native','size'),native=('native','sum'),native_quality=('qc_atacama',lambda x: int((x&m.loc[x.index,'native']).sum()))).reset_index();counts.to_csv(O/'class_recovery.csv',index=False)
# Audit original local slab vs Slab2; datum ambiguity not silently harmonized.
q=m[m.source.eq('ATACAMA_TEMP')&m.native].copy();q['slab_diff']=q.slab_depth-q.slab; q.groupby('class').slab_diff.agg(['count','median',lambda x: x.abs().median(),lambda x:x.abs().quantile(.9)]).to_csv(O/'slab_model_comparison.csv')
# Fixed geographical sectors, not selected using strain. Show native and high quality counts.
sectors=[('Taltal_25_26',-70.8,-68.5,-26,-25),('Paranal_24_25',-71,-68.5,-25,-24),('Atacama_26_27',-71,-68,-27,-26),('Copiapo_27_28',-71,-68,-28,-27)]
rows=[]
for name,w,e,s,n in sectors:
 a=m[m.longitude.between(w,e)&m.latitude.between(s,n)&m.source.eq('ATACAMA_TEMP')&m.native];b=g[g.lon.between(w,e)&g.lat.between(s,n)]
 for c,z in a.groupby('class'):
  rows.append(dict(sector=name,classification=c,n=len(z),quality=int(z.qc_atacama.sum()),unique_pixels=z.pixel.nunique(),geodetic_pixels=len(b),median_depth=z.depth.median()))
pd.DataFrame(rows).to_csv(O/'sector_support.csv',index=False)
# Regional comparison conditional on observed all-depth tectonic footprint, 1-degree latitude and 25 km slab depth bins.
# Rank among occupied native pixels using area weighting; compare upper plate to same footprint (not detection or rate).
res=[]
for src in ['PERU_GJI_2026','CHILE_ESSD_2026','ATACAMA_TEMP']:
 for quality in ([False,True] if src=='ATACAMA_TEMP' else [False]):
  a=m[m.source.eq(src)&m.native&m['class'].isin(['upper_plate','interface','intraslab'])&m.depth.ge(0)].copy()
  if quality:a=a[a.qc_atacama]
  a=a.join(G[['area','lat','slab']+[f'{x}{k}' for x in ['norm','short','ext','shear'] for k in (5,10,20)]],on='pixel',rsuffix='_grid');a['latbin']=np.floor(a.lat);a['slabbin']=np.floor(a.slab_grid/25);a=a.dropna(subset=['slabbin'])
  for metric in ['norm','short','ext','shear']:
   for k in (5,10,20):
    col=f'{metric}{k}';parts=[]
    for _,b in a.groupby(['latbin','slabbin']):
     p=b[['pixel',col,'area']].drop_duplicates('pixel').dropna().sort_values(col)
     if len(p)<10:continue
     # Midrank with tie handling by area.
     ag=p.groupby(col).area.sum(); ranks=(ag.cumsum()-.5*ag)/ag.sum();c=b[['pixel','class','time','latitude',col]].copy();c['rank']=c[col].map(ranks);parts.append(c)
    if not parts:continue
    z=pd.concat(parts);z['day']=z.time.dt.floor('D');z['latblock']=np.floor(z.latitude/.5)
    for cls,c in z.groupby('class'):
     for weight,v in [('record',c),('pixel_day',c.drop_duplicates(['pixel','day'])),('pixel',c.drop_duplicates('pixel'))]:
      # Resample geographic latitude blocks for descriptive sensitivity (not calibrated statistical CI).
      blocks=v.groupby('latblock')['rank'].agg(['sum','count']);rng=np.random.default_rng(20261213);lo=hi=np.nan
      if len(blocks)>=5:
       draw=rng.integers(len(blocks),size=(999,len(blocks)));vals=blocks['sum'].to_numpy()[draw].sum(1)/blocks['count'].to_numpy()[draw].sum(1);lo,hi=np.quantile(100*(vals-.5),[.025,.975])
      res.append(dict(source=src,quality=quality,metric=metric,scale=k,classification=cls,weighting=weight,n=len(v),pixels=v.pixel.nunique(),blocks=len(blocks),departure_pp=100*(v['rank'].mean()-.5),block_low=lo,block_high=hi))
pd.DataFrame(res).to_csv(O/'conditional_strain_rank.csv',index=False)
# Candidate relocated clusters, purely seismic selection. Fit orthogonal plane on early events, evaluate later events.
# Restrict to source-defined upper plate, depth >=0, uncertainties <=5 km, gap <=180, native support. No geodetic values used in ranking.
q=m[m.qc_atacama&m.native&m['class'].eq('upper_plate')&m.depth.ge(0)&m.growclust_cluster.notna()].copy(); geo=Transformer.from_crs(4326,'+proj=laea +lat_0=-26 +lon_0=-70 +datum=WGS84 +units=m',always_xy=True);X,Y=geo.transform(q.longitude.to_numpy(),q.latitude.to_numpy());q['X']=X/1000;q['Y']=Y/1000;out=[]
for cid,c in q.groupby('growclust_cluster'):
 if len(c)<30:continue
 c=c.sort_values('time');a=c.iloc[:int(len(c)*.65)];b=c.iloc[int(len(c)*.65):];p=a[['X','Y','depth']].to_numpy();center=p.mean(0);_,s,v=np.linalg.svd(p-center,full_matrices=False);normal=v[-1]; dist=abs((b[['X','Y','depth']].to_numpy()-center)@normal);dip=np.rad2deg(np.arccos(abs(normal[2])));ratio=s[-1]/max(s[1],1e-12);elong=s[1]/max(s[0],1e-12);out.append(dict(cluster=int(cid),n=len(c),early=len(a),late=len(b),lon=c.longitude.median(),lat=c.latitude.median(),depth=c.depth.median(),span_days=(c.time.max()-c.time.min()).days,dip_deg=dip,planarity_ratio=ratio,second_first_ratio=elong,holdout_median_distance_km=np.median(dist),holdout_p90_distance_km=np.quantile(dist,.9),median_horizontal_unc_km=c.max_horizontal_uncertainty.median(),median_vertical_unc_km=c.vertical_uncertainty.median(),candidate=ratio<=.35 and elong>=.25 and np.median(dist)<=3 and (c.time.max()-c.time.min()).days>=90))
pd.DataFrame(out).to_csv(O/'candidate_seismic_planes.csv',index=False)
# export geometry and magnitudes for further tests; not pooled rates.
m.loc[m.native,['source','time','longitude','latitude','depth','class','pixel','slab','slab_unc','slab_relative','qc_atacama','upper_proxy','growclust_cluster','max_horizontal_uncertainty','vertical_uncertainty','magnitude_reported','magnitude_type_reported']].to_csv(O/'native_events.csv.gz',index=False,compression='gzip');g.to_csv(O/'native_geodetic.csv.gz',index=False,compression='gzip')
print('Verified',len(checks),'files; native pixels',len(g));print(audit);print(counts.to_string(index=False));print(pd.DataFrame(out).sort_values('n',ascending=False).head(12).to_string(index=False) if out else 'No eligible plane groups')
# Recompute fixed A-C corridor offsets from native geodetic pixels and source-defined upper-plate records.
geo_wgs=Geod(ellps='WGS84');edges=np.arange(-52.5,53,5);cent=(edges[:-1]+edges[1:])/2

def corridor_coords(lon,lat,az,lo,la):
    lo=np.asarray(lo);la=np.asarray(la);bearing,_,dist=geo_wgs.inv(np.full(lo.shape,lon),np.full(la.shape,lat),lo,la);angle=np.deg2rad(bearing-az);return dist/1000*np.sin(angle),dist/1000*np.cos(angle)

def quantile_mass(p,quantile=.5):
    p=np.asarray(p,float);valid=np.isfinite(p)&(p>0);ii=np.flatnonzero(valid)
    if not len(ii):return np.nan
    c=np.r_[0,np.cumsum(p[ii]/p[ii].sum())];j=min(np.searchsorted(c[1:],quantile),len(ii)-1)
    return edges[ii[j]]+5*(quantile-c[j])/(c[j+1]-c[j])
cr=[]; profiles=[]
for name,lon,lat,az in [('A',-70.134337,-17.886977,116.354649),('B',-70.118310,-19.283023,70.735730),('C',-70.385634,-24.787675,12.301716)]:
    gx,gy=corridor_coords(lon,lat,az,g.lon,g.lat);q=m[m.native&m['class'].eq('upper_plate')].copy();ex,ey=corridor_coords(lon,lat,az,q.longitude,q.latitude);q['x']=ex;q['y']=ey
    s,c=np.sin(np.deg2rad(az)),np.cos(np.deg2rad(az));T=tensors[10][:,base];nn=c*c*T[0]+s*s*T[1]-2*s*c*T[2]
    for half in (15,25,50):
        take=(abs(gx)<52.5)&(abs(gy)<=half);df=pd.DataFrame({'bin':np.digitize(gx[take],edges)-1,'nn':nn[take]});gr=df.groupby('bin').nn.agg(['median','count']).reindex(range(len(cent)));v=gr['median'].where(gr['count']>=3).to_numpy();valid=np.isfinite(v);west=np.abs(v[(cent<=-35)&valid]);east=np.abs(v[(cent>=35)&valid]);p=np.full(len(cent),np.nan)
        if min(len(west),len(east))>=2:p=np.maximum(np.abs(v)-(np.median(west)+np.median(east))/2,0)
        mg=quantile_mass(p); width=quantile_mass(p,.9)-quantile_mass(p,.1)
        profiles.extend(dict(sector=name,half_km=half,x=x,nn10=a,geodetic_excess=b,pixels=n) for x,a,b,n in zip(cent,v,p,gr['count']))
        for src in ('PERU_GJI_2026','CHILE_ESSD_2026','ATACAMA_TEMP'):
            for policy in ('published_all','nonnegative'):
                z=q[q.source.eq(src)&(q.y.abs()<=half)&(q.x.abs()<=52.5)].copy()
                if policy=='nonnegative':z=z[z.depth.ge(0)]
                z=z[z.depth.notna()];count=np.histogram(z.x,edges)[0];count[~valid]=0;n=int(count.sum());ms=quantile_mass(count) if n>=10 and np.count_nonzero(count)>=3 else np.nan
                # Calendar-quarter block resampling, conditional on the fixed geodetic profile.
                yrs={'PERU_GJI_2026':(2022,2024),'CHILE_ESSD_2026':(2018,2021),'ATACAMA_TEMP':(2020,2024)}[src];qi=(z.time.dt.year-yrs[0])*4+(z.time.dt.month-1)//3
                bins=np.array([np.histogram(z.loc[qi.eq(i),'x'],edges)[0] for i in range((yrs[1]-yrs[0]+1)*4)]);bins[:,~valid]=0;occupied_q=int(np.count_nonzero(bins.sum(1)));low=high=np.nan
                if np.isfinite(ms+mg) and occupied_q>=6:
                    rng=np.random.default_rng(20261213);boot=bins[rng.integers(len(bins),size=(999,len(bins)))].sum(1);deltas=[quantile_mass(b)-mg for b in boot if b.sum()>0 and np.count_nonzero(b)>=3];
                    if len(deltas)>=100:low,high=np.quantile(deltas,[.025,.975])
                cr.append(dict(sector=name,source=src,half_km=half,depth_policy=policy,n=n,occupied_bins=int(np.count_nonzero(count)),valid_bins=int(valid.sum()),west_bins=len(west),east_bins=len(east),strain_median=mg,strain_width_10_90=width,seismic_median=ms,offset=ms-mg,nonempty_quarters=occupied_q,quarter_low=low,quarter_high=high))
pd.DataFrame(cr).to_csv(O/'native_corridor_offsets.csv',index=False);pd.DataFrame(profiles).to_csv(O/'native_corridor_profiles.csv',index=False)
# Robustness of two exploratory plane candidates. Angles from E,N are local LAEA approximations.
# Resampling of training points is a sampling sensitivity, not a formal hypocentre-error interval.
plane_rows=[]; candidates=pd.DataFrame(out)
if len(candidates):
    for cid in candidates.loc[candidates.candidate,'cluster']:
        c=q=None
        c=m[m.qc_atacama&m.native&m['class'].eq('upper_plate')&m.depth.ge(0)&m.growclust_cluster.eq(cid)].sort_values('time').copy()
        X,Y=geo.transform(c.longitude.to_numpy(),c.latitude.to_numpy());c['X']=X/1000;c['Y']=Y/1000;arr=c[['X','Y','depth']].to_numpy();ntrain=int(len(c)*.65);a=arr[:ntrain];center=a.mean(0);_,s,v=np.linalg.svd(a-center,full_matrices=False);normal=v[-1];normal*=1 if normal[2]>=0 else -1
        def plane_dip(n):return np.rad2deg(np.arccos(np.clip(abs(n[2]),0,1)))
        def surface(n,cen):return cen[:2]+cen[2]*n[2]*n[:2]/max(np.dot(n[:2],n[:2]),1e-12)
        proj=surface(normal,center);dproj=np.linalg.norm(proj-center[:2]);rng=np.random.default_rng(20261213);dips=[];angles=[];projs=[]
        for _ in range(500):
            z=a[rng.integers(len(a),size=len(a))];ctr=z.mean(0);_,_,vv=np.linalg.svd(z-ctr,full_matrices=False);no=vv[-1];dips.append(plane_dip(no));angles.append(np.rad2deg(np.arccos(np.clip(abs(no@normal),0,1))));projs.append(np.linalg.norm(surface(no,ctr)-proj))
        inv=Transformer.from_crs(geo.target_crs,4326,always_xy=True);plon,plat=inv.transform(*(proj*1000));gX,gY=geo.transform(g.lon.to_numpy(),g.lat.to_numpy());rr=np.hypot(gX/1000-proj[0],gY/1000-proj[1]);axang=np.rad2deg(np.arctan2(normal[1],normal[0]))%180
        t=tensors[10][:,base];nxy=normal[:2]/max(np.linalg.norm(normal[:2]),1e-12);normstrain=nxy[0]**2*t[0]+nxy[1]**2*t[1]+2*nxy[0]*nxy[1]*t[2]
        close=rr<=10;ring=(rr>10)&(rr<=25);angles_local=np.abs((g.axis10.to_numpy()-axang+90)%180-90)
        plane_rows.append(dict(cluster=int(cid),n=len(c),first=str(c.time.min()),last=str(c.time.max()),dip=plane_dip(normal),dip_p05=np.quantile(dips,.05),dip_p95=np.quantile(dips,.95),normal_angle_change_p90=np.quantile(angles,.9),surface_extrapolation_km=dproj,surface_lon=plon,surface_lat=plat,surface_projection_spread_p90_km=np.quantile(projs,.9),early_span_axis1_km=np.ptp((a-center)@v[0]),early_span_axis2_km=np.ptp((a-center)@v[1]),early_span_normal_km=np.ptp((a-center)@v[2]),surface_pixels_10km=int(close.sum()),surface_pixels_10_25km=int(ring.sum()),normal_strain_10km=np.median(normstrain[close]) if close.any() else np.nan,normal_strain_ring=np.median(normstrain[ring]) if ring.any() else np.nan,short_axis_angle_deg=np.median(angles_local[close]) if close.any() else np.nan,median_depth_to_slab_km=c.slab_relative.median()))
        c.to_csv(O/f'cluster_{int(cid)}_events.csv',index=False)
pd.DataFrame(plane_rows).to_csv(O/'candidate_geometry_sensitivity.csv',index=False)
print('Corridors 25 km:');print(pd.DataFrame(cr).query("half_km==25 and depth_policy=='nonnegative'").round(2).to_string(index=False));print('Geometry:',pd.DataFrame(plane_rows).round(2).to_string(index=False))
