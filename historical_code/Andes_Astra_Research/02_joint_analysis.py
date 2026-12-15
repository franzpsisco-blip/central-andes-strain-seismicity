"""Joint geodetic–seismic analysis, using Stage 2 and audited Stage 3 tables.
No cross-catalogue pooling, no physical coupling inference, no filling of gaps.
Python 3.10+. Run via run_all.py, or directly with --input --audit --out.
"""
import argparse, json, zipfile, tempfile, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import rasterio as rio
from pyproj import Geod
from scipy.spatial import cKDTree
import fiona
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.ticker import MaxNLocator, FuncFormatter
from matplotlib.patches import Patch

PE='PERU_GJI_2026'; CH='CHILE_ESSD_2026'; AT='ATACAMA_TEMP'; OSC='OSC'; US='USGS_2018_2025'
NAMES={PE:'Peru GJI',CH:'Chile ESSD',AT:'Atacama TEMP',OSC:'Bolivia OSC',US:'USGS'}
COL={PE:'#3B7770',CH:'#756583',AT:'#B18C55',OSC:'#A36E59',US:'#546D82'}
REG={'upper_plate':'#A66A54','interface':'#3B7770','intraslab':'#756583','unclassified':'#667D85'}
REGNAME={'upper_plate':'Upper plate','interface':'Interface','intraslab':'Intraslab','unclassified':'Unclassified'}
INK='#303C3C'; GREY='#788482'; CM=LinearSegmentedColormap.from_list('mineral',['#F2EEE6','#B5C8BC','#79A095','#356D69','#4D435F']); CM.set_bad((0,0,0,0))
GEO=Geod(ellps='WGS84'); EDGES=np.arange(-52.5,53,5); CENT=(EDGES[1:]+EDGES[:-1])/2
SCALES=(5,10,20); METRICS=('norm','short','ext','shear'); MNAME={'norm':'Tensor norm','short':'Shortening','ext':'Extension','shear':'Max. engineering shear'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7.5,'axes.labelsize':7.5,'axes.titlesize':8,'axes.titleweight':'bold','axes.titlelocation':'left','axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,'axes.edgecolor':'#a0aaa4','xtick.labelsize':7,'ytick.labelsize':7,'xtick.major.size':2.7,'ytick.major.size':2.7,'text.color':INK,'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK,'legend.fontsize':6.6,'legend.frameon':False,'pdf.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white'})

def file(root,pat):
    q=list(root.rglob(pat)); assert len(q)==1,(pat,q); return q[0]

def grid(root):
    with rio.open(file(root,'VE_V15*.tif')) as ds:
        tr=ds.transform; shape=ds.shape; crs=ds.crs; e=ds.read(1,masked=True).astype(float).filled(np.nan)
    assert crs.to_epsg()==4326 and tr.e<0 and tr.b==tr.d==0
    def aligned(pat):
        with rio.open(file(root,pat)) as ds:
            assert ds.crs==crs and ds.shape==shape and ds.transform.almost_equals(tr)
            return ds.read(1,masked=True).astype(float).filled(np.nan)
    n=aligned('VN_V15*.tif'); t={k:np.stack([aligned(f'V15_STRAIN_{s}_{k}KM*.tif') for s in ('EXX','EYY','EXY')]) for k in SCALES}
    mask=np.isfinite(e+n)&np.isfinite(t[10]).all(0)
    extent=(tr.c,tr.c+tr.a*shape[1],tr.f+tr.e*shape[0],tr.f)
    return tr,shape,mask,e,n,t,extent

def sample(path,lon,lat,slab=False):
    lon=np.asarray(lon);lat=np.asarray(lat)
    with rio.open(path) as ds:
        if slab: lon=lon%360
        rr,cc=map(np.asarray,rio.transform.rowcol(ds.transform,lon,lat)); ok=(rr>=0)&(cc>=0)&(rr<ds.height)&(cc<ds.width)
        a=ds.read(1,masked=True).astype(float).filled(np.nan); out=np.full(lon.shape,np.nan);out[ok]=a[rr[ok],cc[ok]]
    return out

def coords(s,lon,lat):
    lon=np.asarray(lon);lat=np.asarray(lat); az,_,d=GEO.inv(np.full(lon.shape,s['lon']),np.full(lat.shape,s['lat']),lon,lat); an=np.deg2rad(az-s['az']);return d/1000*np.sin(an),d/1000*np.cos(an)

def forward(s,x,y):
    x,y=np.broadcast_arrays(np.asarray(x,float),np.asarray(y,float));az=np.deg2rad(s['az']);e=x*np.cos(az)+y*np.sin(az);n=-x*np.sin(az)+y*np.cos(az);return GEO.fwd(np.full(x.shape,s['lon']),np.full(x.shape,s['lat']),np.degrees(np.arctan2(e,n)),1000*np.hypot(e,n))[:2]

def pick_sections(g,ev,out):
    sections=[dict(key='A',name='San Francisco',lon=-70.134337,lat=-17.886977,az=116.354649,source=PE,selection='Fixed mapped-fault corridor'),dict(key='B',name='Atajaña',lon=-70.118310,lat=-19.283023,az=70.735730,source=PE,selection='Fixed mapped-fault corridor')]
    # Candidate E-W regional transects on a prespecified grid. Choose by bilateral coverage,
    # then early occupied upper-plate bins/counts, never using strain amplitudes or offset.
    a=ev[ev.source.eq(AT)&ev['class'].eq('upper_plate')&ev.depth.ge(0)&ev.time.dt.year.le(2021)]
    b=g[g.lat.between(-26.6,-24.4)&g.lon.between(-71,-68)]
    cand=[]
    for lat in np.arange(-25.9,-25.09,.2):
      for lon in np.arange(-70.1,-69.09,.2):
        s=dict(key='C',name='Taltal',lon=float(lon),lat=float(lat),az=0.,source=AT,selection='Exploratory E–W regional corridor; early seismic support, bilateral geodesy')
        x,y=coords(s,b.lon,b.lat); count=np.histogram(x[abs(y)<=25],EDGES)[0]; valid=count>=3
        ex,ey=coords(s,a.longitude,a.latitude); h=np.histogram(ex[abs(ey)<=25],EDGES)[0];h[~valid]=0
        west=int(valid[CENT<=-35].sum());east=int(valid[CENT>=35].sum());elig=west>=2 and east>=2 and valid.sum()>=16 and h.sum()>=20 and np.count_nonzero(h)>=5
        cand.append(dict(**s,west_bins=west,east_bins=east,valid_bins=int(valid.sum()),early_n=int(h.sum()),early_occupied=int(np.count_nonzero(h)),eligible=elig))
    c=pd.DataFrame(cand).sort_values(['eligible','early_occupied','early_n','valid_bins','lat','lon'],ascending=[False,False,False,False,True,True]);c['selected']=False
    if c.eligible.any():
      row=c.iloc[0];c.loc[row.name,'selected']=True;sections.append({k:row[k] for k in ('key','name','lon','lat','az','source','selection')})
    else:sections.append(dict(key='C',name='Paranal',lon=-70.385634,lat=-24.787675,az=12.301716,source=AT,selection='Fixed fallback; bilateral contrast unavailable if flank missing'))
    c.to_csv(out/'taltal_selection.csv',index=False)
    # The previously screened Bolivian regional transect is contextual, not a fault.
    sections.append(dict(key='D',name='Bolivia',lon=-67.,lat=-21.5,az=0.,source=OSC,selection='Fixed E–W regional corridor; unclassified seismic context'))
    pd.DataFrame(sections).to_csv(out/'sections.csv',index=False)
    return sections

def qmass(p,q=.5):
    p=np.asarray(p,float);i=np.flatnonzero(np.isfinite(p)&(p>0))
    if not len(i):return np.nan
    c=np.r_[0,np.cumsum(p[i]/p[i].sum())];j=min(np.searchsorted(c[1:],q),len(i)-1);return EDGES[i[j]]+5*(q-c[j])/(c[j+1]-c[j])

def normal(s,t):
    a=np.deg2rad(s['az']);c=np.cos(a);d=np.sin(a);return c*c*t[0]+d*d*t[1]-2*c*d*t[2]

def profile(g,x,y,v,half):
    take=(abs(x)<52.5)&(abs(y)<=half)&np.isfinite(v);h=pd.DataFrame({'bin':np.digitize(x[take],EDGES)-1,'v':v[take]}).groupby('bin').v.agg(median='median',count='count',q25=lambda x:x.quantile(.25),q75=lambda x:x.quantile(.75)).reindex(range(len(CENT)));h.loc[h['count']<3,['median','q25','q75']]=np.nan;return h

def mass(v,rule):
    v=np.abs(v);w=v[(CENT<=-35)&np.isfinite(v)];e=v[(CENT>=35)&np.isfinite(v)]
    if rule=='absolute':return v
    if min(len(w),len(e))<2:return np.full(len(v),np.nan)
    bg=(np.median(w)+np.median(e))/2 if rule=='equal_flanks' else max(np.median(w),np.median(e));return np.maximum(v-bg,0)

def bins(z):return np.histogram(z.x,EDGES)[0]

def quarter_ci(z,valid,mg,src):
    years={PE:(2022,2024),CH:(2018,2021),AT:(2020,2024)}; y0,y1=years[src];iq=(z.time.dt.year-y0)*4+(z.time.dt.month-1)//3
    b=np.array([bins(z[iq.eq(i)]) for i in range((y1-y0+1)*4)]);b[:,~valid]=0;nq=int(np.count_nonzero(b.sum(1)))
    if nq<6 or not np.isfinite(mg):return np.nan,np.nan,nq
    r=np.random.default_rng(20261213);draw=b[r.integers(len(b),size=(999,len(b)))].sum(1);v=[qmass(a)-mg for a in draw if a.sum()>=10 and np.count_nonzero(a)>=3]
    return (*np.quantile(v,[.025,.975]),nq) if len(v)>=100 else (np.nan,np.nan,nq)

def corridors(root,g,ev,sections,t,e,n,mask,out):
    rows=[];offsets=[];data={};dem=file(root,'DEM_FULL_RECTANGLE_UNMASKED_GEOREFERENCED.tif');slab=file(root,'sam_slab2_dep*.grd');unc=file(root,'sam_slab2_unc*.grd')
    for s in sections:
      gx,gy=coords(s,g.lon,g.lat);near=ev[ev.longitude.between(s['lon']-1.6,s['lon']+1.6)&ev.latitude.between(s['lat']-1.6,s['lat']+1.6)].copy();near['x'],near['y']=coords(s,near.longitude,near.latitude);near=near[near.x.abs()<52.5]
      v=np.cos(np.deg2rad(s['az']))*e[mask]-np.sin(np.deg2rad(s['az']))*n[mask]
      n10=normal(s,t[10])
      for half in (15,25,50):
        pp=profile(g,gx,gy,v,half);pp.columns=['vn','n','vn_q25','vn_q75'];pp['x']=CENT
        for k in SCALES:
          h=profile(g,gx,gy,normal(s,t[k]),half);pp[f'nn{k}']=h['median'];pp[f'nn{k}_n']=h['count']
        pp['section']=s['key'];pp['half_km']=half;rows.append(pp.copy())
        for k in SCALES:
          v0=pp[f'nn{k}'].to_numpy();valid=np.isfinite(v0)
          for rule in ('absolute','equal_flanks','higher_flank'):
            p=mass(v0,rule);mg=qmass(p);wg=qmass(p,.9)-qmass(p,.1)
            for src in (PE,CH,AT):
              a=near[(near.source==src)&near['class'].eq('upper_plate')&near.y.abs().le(half)&near.depth.ge(0)].copy();idx=np.digitize(a.x,EDGES)-1;a=a[valid[idx]]
              for qual in (['all','strict','post2021'] if src==AT else ['all']):
                z=a if qual=='all' else (a[a.qc_atacama] if qual=='strict' else a[a.time.dt.year.ge(2022)])
                count=bins(z);nr=int(count.sum());ms=qmass(count) if nr>=10 and np.count_nonzero(count)>=3 else np.nan;off=ms-mg
                lo=hi=np.nan;nq=0
                if k==10 and rule=='equal_flanks' and qual=='all' and np.isfinite(off):lo,hi,nq=quarter_ci(z,valid,mg,src)
                offsets.append(dict(section=s['key'],source=src,half_km=half,scale_km=k,background=rule,quality=qual,n=nr,occupied_bins=int(np.count_nonzero(count)),valid_bins=int(valid.sum()),geodetic_median=mg,geodetic_width=wg,seismic_median=ms,offset=off,quarter_low=lo,quarter_high=hi,quarters=nq))
        if half==25:
          xs=np.linspace(-52.5,52.5,211);lo,la=forward(s,xs,np.zeros(len(xs)));d=pd.DataFrame({'x':xs,'elev':sample(dem,lo,la)/1000,'slab':-sample(slab,lo,la,True),'unc':sample(unc,lo,la,True)});section=near[near.y.abs().le(half)].copy();data[s['key']]=(s,pp,d,section)
    pd.concat(rows).to_csv(out/'corridor_profiles.csv',index=False);off=pd.DataFrame(offsets);off.to_csv(out/'corridor_sensitivity.csv',index=False);return data,off

def contrast(g,ev,out):
    """Common-stratum contrast upper plate minus intraslab. Area-weighted midranks
    of occupied tectonic pixels, same stratum weights for both classes.
    Weight=min(n_upper,n_slab) per stratum. Not rates, not a calibrated null.
    """
    rows=[]; strata_rows=[]
    cols=['pixel','area','lat','slab']+[f'{m}{k}' for m in METRICS for k in SCALES]
    for src in (PE,CH,AT):
      for qc in (['all','strict'] if src==AT else ['all']):
        a=ev[ev.source.eq(src)&ev['class'].isin(['upper_plate','interface','intraslab'])&ev.depth.ge(0)].copy()
        if qc=='strict':a=a[a.qc_atacama]
        a=a.merge(g[cols],on='pixel',suffixes=('','_grid'),validate='many_to_one');a['latbin']=np.floor(a.lat);a['slabbin']=np.floor(a.slab_grid/25);a['day']=a.time.dt.floor('D');a=a.dropna(subset=['slabbin'])
        for k in SCALES:
          for metric in METRICS:
            col=f'{metric}{k}';parts=[]
            for (lat,sl),b in a.groupby(['latbin','slabbin']):
              p=b[['pixel',col,'area']].drop_duplicates('pixel').dropna()
              if len(p)<10:continue
              r=p.groupby(col).area.sum().sort_index();r=(r.cumsum()-.5*r)/r.sum();z=b[['class','pixel','day',col]].copy();z['rank']=z[col].map(r);z=z.dropna(subset=['rank']);z['latbin']=lat;z['slabbin']=sl;parts.append(z)
            if not parts:continue
            z=pd.concat(parts,ignore_index=True)
            for w,q in [('record',z),('pixel_day',z.drop_duplicates(['class','pixel','day'])),('pixel',z.drop_duplicates(['class','pixel']))]:
              rr=[]
              for (lat,sl),b in q.groupby(['latbin','slabbin']):
                u=b.loc[b['class'].eq('upper_plate'),'rank'];v=b.loc[b['class'].eq('intraslab'),'rank'];nu=len(u);nv=len(v)
                if min(nu,nv)<3:continue
                weight=min(nu,nv);delta=100*(u.mean()-v.mean());rr.append(dict(lat=lat,slab=sl,weight=weight,delta=delta,upper=nu,intraslab=nv,upper_rank=100*u.mean(),intraslab_rank=100*v.mean()))
              if not rr:continue
              r=pd.DataFrame(rr);r['wd']=r.weight*r.delta;value=r.wd.sum()/r.weight.sum();blocks=r.groupby('lat')[['wd','weight']].sum();lo=hi=np.nan
              if len(blocks)>=5:
                rng=np.random.default_rng(20261213);idx=rng.integers(len(blocks),size=(999,len(blocks)));vv=blocks.wd.to_numpy()[idx].sum(1)/blocks.weight.to_numpy()[idx].sum(1);lo,hi=np.quantile(vv,[.025,.975])
              rows.append(dict(source=src,quality=qc,scale=k,metric=metric,weighting=w,contrast_pp=value,block_low=lo,block_high=hi,n_strata=len(r),n_latitude_blocks=len(blocks),upper_n=int(r.upper.sum()),intraslab_n=int(r.intraslab.sum())))
              if k==10 and w=='pixel':strata_rows.extend(dict(source=src,quality=qc,metric=metric,**rec) for rec in rr)
    d=pd.DataFrame(rows);d.to_csv(out/'matched_regime_contrast.csv',index=False);pd.DataFrame(strata_rows).to_csv(out/'matched_stratum_details.csv',index=False);return d

def save(fig,out,name,dpi):
    for ext in ('png','pdf','svg','tif'):
      kw={'pil_kwargs':{'compression':'tiff_lzw'}} if ext=='tif' else {}
      fig.savefig(out/f'{name}.{ext}',dpi=dpi,**kw)
    plt.close(fig)

def frame(ax,extent):
    ax.set_xlim(extent[0],extent[1]);ax.set_ylim(extent[2],extent[3]);ax.set_aspect(1/np.cos(np.deg2rad((extent[2]+extent[3])/2)))
    ax.xaxis.set_major_locator(MaxNLocator(4));ax.yaxis.set_major_locator(MaxNLocator(5));ax.xaxis.set_major_formatter(FuncFormatter(lambda v,_:f'{abs(v):g}°W'));ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_:f'{abs(v):g}°S'))

def figure1(root,g,ev,sections,mask,t,extent,out,dpi):
    # All plotted points are native-supported. No invented country boundaries.
    bounds=(float(g.lon.min()-.25),float(g.lon.max()+.25),float(g.lat.min()-.25),float(g.lat.max()+.25))
    fault=[]
    with fiona.open(file(root,'gem_active_faults.gpkg'),layer='gem_active_faults') as f:
      for feat in f.filter(bbox=bounds[:1]+bounds[2:3]+bounds[1:2]+bounds[3:4]):
        geo=feat.geometry
        if geo and geo.type in ('LineString','MultiLineString'):
          for q in ([geo.coordinates] if geo.type=='LineString' else geo.coordinates):fault.append(np.asarray(q)[:,:2])
    mag=np.sqrt(t[10][0]**2+t[10][1]**2+2*t[10][2]**2);mag[~mask]=np.nan;sl=np.full(mask.shape,np.nan);sl[mask]=g.slab.to_numpy()
    with rio.open(file(root,'DEM_FULL_RECTANGLE_UNMASKED_GEOREFERENCED.tif')) as dem:
      dem_a=dem.read(1,masked=True).astype(float).filled(np.nan);db=dem.bounds;dem_ext=(db.left,db.right,db.bottom,db.top);assert dem.crs.to_epsg()==4326
    dy,dx=np.gradient(dem_a);aspect=np.arctan2(-dx,dy);relief=np.where(np.hypot(dx,dy)>1.,.89+.045*np.cos(aspect-2.4),.94);relief[~np.isfinite(dem_a)]=np.nan
    fig,axs=plt.subplots(2,2,figsize=(183/25.4,9.5));fig.subplots_adjust(left=.09,right=.98,top=.97,bottom=.165,wspace=.10,hspace=.13)
    for i,(ax,src) in enumerate(zip(axs.ravel(),[None,PE,CH,AT])):
      ax.set_facecolor('#f6f5f0');ax.imshow(relief,extent=dem_ext,origin='upper',cmap='gray',vmin=0,vmax=1,alpha=.75,zorder=-1,interpolation='nearest',rasterized=True);im=ax.imshow(mag,extent=extent,origin='upper',cmap=CM,vmin=0,vmax=150,interpolation='nearest',alpha=1 if src is None else .35,zorder=0,rasterized=True)
      ax.add_collection(LineCollection(fault,colors='#4c5551',linewidths=.40,alpha=.70,zorder=2));ax.contour(np.linspace(extent[0],extent[1],mask.shape[1],endpoint=False)+(extent[1]-extent[0])/mask.shape[1]/2,np.linspace(extent[3],extent[2],mask.shape[0],endpoint=False)-(extent[3]-extent[2])/mask.shape[0]/2,sl,levels=[50,100,150,200,250],colors='#73858c',linewidths=.45,zorder=1)
      if src:
        q=ev[ev.source.eq(src)&ev.depth.ge(0)];
        for cl in ('intraslab','interface','upper_plate'):
          b=q[q['class'].eq(cl)];ax.scatter(b.longitude,b.latitude,s=magnitude_size(b)*(.55 if cl=='upper_plate' else .14),c=REG[cl],alpha=.78 if cl=='upper_plate' else .35,lw=0,zorder=4 if cl=='upper_plate' else 3,rasterized=True)
        ax.set_title(f'{chr(97+i)}  {NAMES[src]}',fontsize=8)
      else:
        for src2,m in [(OSC,'D'),(US,'^')]:
          q=ev[ev.source.eq(src2)];ax.scatter(q.longitude,q.latitude,s=4,facecolors='none',edgecolors=COL[src2],marker=m,lw=.35,alpha=.7,zorder=3,rasterized=True)
        ax.set_title('a  Geodetic strain and regional context')
        # Regularly spaced principal shortening axes (unoriented), lengths scaled to strain.
        stride=20; ii,jj=np.unravel_index(g.pixel.to_numpy(),mask.shape);sel=(ii%stride==0)&(jj%stride==0)&g.short10.gt(0)&np.isfinite(g.axis10)
        q=g.loc[sel];theta=np.deg2rad(q.axis10.to_numpy());length=0.105*np.minimum(q.short10.to_numpy(),150)/150
        dx=length*np.cos(theta)/np.cos(np.deg2rad(q.lat.to_numpy()));dy=length*np.sin(theta)
        segments=np.stack([np.c_[q.lon-dx,q.lat-dy],np.c_[q.lon+dx,q.lat+dy]],axis=1)
        ax.add_collection(LineCollection(segments,colors='#F8F6F0',linewidths=1.0,zorder=4));ax.add_collection(LineCollection(segments,colors='#303C3C',linewidths=.48,zorder=4.1))
      for s in sections:
        lo,la=forward(s,[-52.5,52.5,52.5,-52.5,-52.5],[-25,-25,25,25,-25]);ax.plot(lo,la,c=INK,lw=.75,zorder=5);ax.annotate(s['key'],(s['lon'],s['lat']),xytext=(4,3),textcoords='offset points',fontsize=7,weight='bold',zorder=6,bbox=dict(fc='white',ec='none',alpha=.85,pad=.3))
      frame(ax,bounds)
    cax=fig.add_axes([.26,.101,.50,.012]);fig.colorbar(matplotlib.cm.ScalarMappable(norm=Normalize(0,150),cmap=CM),cax=cax,orientation='horizontal',extend='max',ticks=[0,50,100,150],label=r'Horizontal tensor norm (nstrain yr$^{-1}$)')
    handles=[Line2D([],[],ls='',marker='o',color=REG[k],ms=4,label=REGNAME[k]) for k in ('upper_plate','interface','intraslab')]+[Line2D([],[],ls='',marker=m,mfc='none',mec=COL[s],ms=4,label=NAMES[s]+' (unclassified)') for s,m in [(OSC,'D'),(US,'^')]]+[Line2D([],[],color='#4c5551',lw=.8,label='Mapped faults'),Line2D([],[],color='#73858c',lw=.7,label='Slab2 depth contours'),Line2D([],[],color=INK,lw=.8,label='Section corridor'),Line2D([],[],color='#303C3C',lw=.8,label='Shortening axis (length scaled)')]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.005),ncol=3,fontsize=6.3,columnspacing=1.2);save(fig,out,'Fig01_Regional_architecture',dpi)

def magnitude_size(q):
    # Marker area in pt². Within each reported magnitude scale, not intensity or energy.
    m=pd.to_numeric(q.magnitude_reported,errors='coerce').to_numpy(float)
    return np.where(np.isfinite(m),np.select([m<2.5,m<4,m<5],[5.,14.,32.],default=70.),8.)

def figure2(data,out,dpi):
    fig,axs=plt.subplots(5,4,figsize=(183/25.4,8.5),sharex=True,gridspec_kw={'height_ratios':[.65,.9,1.1,2.15,1.2]});fig.subplots_adjust(left=.10,right=.985,top=.93,bottom=.26,hspace=.22,wspace=.37)
    for j,(key,(s,p,d,z)) in enumerate(data.items()):
      axs[0,j].set_title(f'{key}  {s["name"]}\n{NAMES[s["source"]]}',fontsize=7.4);axs[0,j].fill_between(d.x.to_numpy(),0,d.elev.to_numpy(),color='#d8d2c4');axs[0,j].plot(d.x,d.elev,color='#837d70',lw=.65)
      axs[1,j].fill_between(CENT,p.vn_q25.to_numpy(),p.vn_q75.to_numpy(),color='#9ab7ac',alpha=.45);axs[1,j].plot(CENT,p.vn,color=COL[PE],lw=1.2)
      for k,c,ls in [(5,'#756583','-'),(10,'#3B7770','--'),(20,'#A66A54','-.')]:axs[2,j].plot(CENT,p[f'nn{k}'],color=c,ls=ls,lw=1.0)
      axs[2,j].axhline(0,color=GREY,lw=.55)
      a=axs[3,j];a.fill_between(d.x.to_numpy(),(d.slab-d.unc).to_numpy(),(d.slab+d.unc).to_numpy(),color='#cbd7db',alpha=.75);a.plot(d.x,d.slab,color='#546D82',lw=1)
      primary=z[z.source.eq(s['source'])&z.depth.ge(0)].copy();
      if s['source']!=OSC:
        for cl in ('intraslab','interface','upper_plate'):
          q=primary[primary['class'].eq(cl)];a.scatter(q.x,q.depth,c=REG[cl],s=magnitude_size(q),alpha=.72 if cl=='upper_plate' else .30,lw=0,rasterized=True,zorder=3 if cl=='upper_plate' else 2)
      else:
        a.scatter(primary.x,primary.depth,marker='D',s=magnitude_size(primary),facecolors='none',edgecolors=COL[OSC],lw=.5,alpha=.65,rasterized=True)
      for src in ([CH] if key=='B' else ([US] if key=='D' else [])):
        q=z[z.source.eq(src)&z.depth.ge(0)&(z['class'].eq('upper_plate') if src==CH else True)];a.scatter(q.x,q.depth,s=magnitude_size(q),facecolors='none',edgecolors=COL[src],marker='s' if src==CH else '^',lw=.5,alpha=.75,rasterized=True,zorder=4)
      depthvals=np.r_[primary.depth.to_numpy(),(d.slab+d.unc).to_numpy()];depthvals=depthvals[np.isfinite(depthvals)];extra=z[z.source.eq(US if key=='D' else CH)&z.depth.ge(0)&(True if key=='D' else z['class'].eq('upper_plate'))].depth.to_numpy() if key in 'BD' else np.array([]);depthvals=np.r_[depthvals,extra];depthvals=depthvals[np.isfinite(depthvals)];a.set_ylim(max(25,np.ceil(depthvals.max()/25)*25) if len(depthvals) else 100,0)
      v=p.nn10.to_numpy();pg=mass(v,'equal_flanks');absolute=not np.isfinite(qmass(pg));pg=mass(v,'absolute') if absolute else pg;ax=axs[4,j]
      if np.nansum(pg)>0:ax.stairs(pg/np.nansum(pg),EDGES,color=COL[PE],lw=1.2,ls=':' if absolute else '-')
      valid=np.isfinite(v)
      if s['source']==OSC:qq=primary
      else:qq=primary[primary['class'].eq('upper_plate')]
      count=bins(qq);count[~valid]=0
      if count.sum()>=10 and np.count_nonzero(count)>=3:ax.stairs(np.where(valid,count/count.sum(),np.nan),EDGES,color=REG['upper_plate'] if s['source']!=OSC else COL[OSC],lw=1.15,ls='--')
      if key=='B':
        c=bins(z[z.source.eq(CH)&z['class'].eq('upper_plate')&z.depth.ge(0)]);c[~valid]=0
        if c.sum()>=10 and np.count_nonzero(c)>=3:ax.stairs(np.where(valid,c/c.sum(),np.nan),EDGES,color=COL[CH],lw=1,ls='-.')
      for row in (1,2,4):
        vv=p.vn.to_numpy() if row==1 else p.nn10.to_numpy()
        for x in CENT[~np.isfinite(vv)]:axs[row,j].axvspan(x-2.5,x+2.5,fc='#e5e7e2',lw=0,zorder=0)
      for i,ax in enumerate(axs[:,j]):
        ax.axvline(0,c=GREY,lw=.55,ls=':',zorder=0);ax.set_xlim(-52.5,52.5);ax.set_xticks([-50,0,50]);ax.yaxis.set_major_locator(MaxNLocator(4));ax.grid(axis='y',color='#e5e8e3',lw=.45);ax.set_axisbelow(True)
        if i==0:ax.set_ylim(bottom=min(0,ax.get_ylim()[0]))
        if i==4:ax.set_ylim(bottom=0)
      def compass(deg):return ['N','NNE','NE','ENE','E','ESE','SE','SSE','S','SSW','SW','WSW','W','WNW','NW','NNW'][int(((deg%360)+11.25)//22.5)%16]
      axs[4,j].set_xlabel(f'{compass(s["az"]-90)} (−) · (+) {compass(s["az"]+90)}\nDistance (km)',fontsize=6.6)
    for i,label in enumerate(['Elevation (km)',r'$v_n$ (mm yr$^{-1}$)',r'$\dot{\epsilon}_{nn}$ (nstrain yr$^{-1}$)','Depth (km)','Mass per 5 km']):axs[i,0].set_ylabel(label)
    h1=[Line2D([],[],color=c,ls=ls,label=f'{k} km') for k,c,ls in [(5,'#756583','-'),(10,'#3B7770','--'),(20,'#A66A54','-.')]]+[Patch(fc='#9ab7ac',alpha=.45,label='Velocity IQR'),Patch(fc='#e5e7e2',label='No geodetic bin')]
    h2=[Line2D([],[],ls='',marker='o',color=c,ms=4,label=REGNAME[cl]) for cl,c in REG.items() if cl!='unclassified']+[Line2D([],[],ls='',marker=m,mfc='none',mec=COL[s],ms=4,label=NAMES[s]) for s,m in [(CH,'s'),(OSC,'D'),(US,'^')]]+[Line2D([],[],color='#546D82',label='Slab2')]
    h3=[Line2D([],[],color=COL[PE],label='Strain excess'),Line2D([],[],color=COL[PE],ls=':',label='Absolute strain (fallback)'),Line2D([],[],color=REG['upper_plate'],ls='--',label='Upper-plate mass'),Line2D([],[],color=COL[CH],ls='-.',label='Chile upper plate (B)'),Line2D([],[],color=COL[OSC],ls='--',label='OSC all depths (D)')]
    hm=[Line2D([],[],ls='',marker='o',color=GREY,ms=np.sqrt(a),label=l) for a,l in [(5,'M <2.5'),(14,'2.5 ≤ M <4'),(32,'4 ≤ M <5'),(70,'M ≥5'),(8,'M missing')]]
    for y,hh,nc in [(.177,h1,5),(.119,h2,4),(.062,h3,3),(.006,hm,5)]:fig.legend(handles=hh,loc='lower center',bbox_to_anchor=(.5,y),ncol=nc,fontsize=6.3,columnspacing=.9,handlelength=1.6)
    save(fig,out,'Fig02_Surface_to_depth',dpi)

def figure3(d,out,dpi):
    fig,axs=plt.subplots(2,2,figsize=(183/25.4,5.5),sharex=True,sharey=True);fig.subplots_adjust(left=.25,right=.97,top=.92,bottom=.19,hspace=.36,wspace=.22)
    subsets=[(PE,'all'),(CH,'all'),(AT,'all'),(AT,'strict')];colors={5:'#756583',10:'#3B7770',20:'#A66A54'};markers={5:'^',10:'o',20:'s'}
    use=d[d.weighting.eq('pixel')];v=use[['contrast_pp','block_low','block_high']].to_numpy(float);v=v[np.isfinite(v)];lim=max(10,np.ceil(np.max(abs(v))/5)*5) if len(v) else 10
    for i,(ax,(src,qual)) in enumerate(zip(axs.ravel(),subsets)):
      ax.axvline(0,c=GREY,lw=.7,ls='--');ax.grid(axis='x',color='#e7eae5',lw=.45);ax.set_axisbelow(True)
      for j,m in enumerate(METRICS):
        for k,shift in zip(SCALES,[-.22,0,.22]):
          q=use[use.source.eq(src)&use.quality.eq(qual)&use.metric.eq(m)&use.scale.eq(k)]
          if not len(q):continue
          r=q.iloc[0];yy=j+shift
          if np.isfinite(r.block_low+r.block_high):ax.hlines(yy,r.block_low,r.block_high,color=colors[k],lw=1)
          ax.scatter(r.contrast_pp,yy,s=27,marker=markers[k],facecolors=colors[k] if np.isfinite(r.block_low) else 'none',edgecolors=colors[k],lw=.85,zorder=3)
      ax.set_xlim(-lim,lim);ax.set_ylim(3.6,-.6);ax.set_yticks(range(4),[MNAME[m] for m in METRICS]);ax.xaxis.set_major_locator(MaxNLocator(5));ax.set_title(f'{chr(97+i)}  {NAMES[src]}'+(' · strict QC' if qual=='strict' else ''),fontsize=7.8)
    fig.supxlabel('Upper-plate minus intraslab strain rank (percentage points)',fontsize=7.5,y=.075)
    fig.legend(handles=[Line2D([],[],ls='',marker=markers[k],color=colors[k],label=f'{k} km',ms=4) for k in SCALES]+[Line2D([],[],ls='',marker='o',mfc='none',mec=GREY,label='Fewer than five latitude blocks',ms=4)],loc='lower center',bbox_to_anchor=(.5,.005),ncol=4,fontsize=6.4)
    save(fig,out,'Fig03_Matched_tectonic_regimes',dpi)

def figure4(data,off,out,dpi):
    # Explicit sensitivity, not an optimized best offset. Each column independent.
    fig,axs=plt.subplots(2,3,figsize=(183/25.4,5.1),gridspec_kw={'height_ratios':[1,1]});fig.subplots_adjust(left=.105,right=.98,top=.91,bottom=.18,wspace=.31,hspace=.46)
    for j,key in enumerate('ABC'):
      s,_,_,_=data[key];ax=axs[0,j];ax.axhline(0,c=GREY,lw=.6);ax.grid(axis='y',color='#e5e8e3',lw=.45);ax.set_axisbelow(True)
      for src,mark,shift in [(PE,'o',-1),(CH,'s',1),(AT,'D',0)]:
        r=off[off.section.eq(key)&off.source.eq(src)&off.scale_km.eq(10)&off.background.eq('equal_flanks')&off.quality.eq('all')].sort_values('half_km');r=r[np.isfinite(r.offset)]
        if r.empty:continue
        x=r.half_km+shift;ax.plot(x,r.offset,c=COL[src],marker=mark,ms=4,lw=1.0)
        for xx,z in zip(x,r.itertuples()):
          if np.isfinite(z.quarter_low+z.quarter_high):ax.vlines(xx,z.quarter_low,z.quarter_high,color=COL[src],lw=.8)
      ax.set_title(f'{chr(97+j)}  {s["name"]}');ax.set_xlim(10,55);ax.set_xticks([15,25,50]);ax.set_xlabel('Half-width (km)');ax.yaxis.set_major_locator(MaxNLocator(5))
      ax=axs[1,j];ax.axhline(0,c=GREY,lw=.6);ax.grid(axis='y',color='#e5e8e3',lw=.45);ax.set_axisbelow(True)
      for rule,c,marker in [('absolute','#8c9893','^'),('equal_flanks','#3B7770','o'),('higher_flank','#A66A54','s')]:
        q=off[off.section.eq(key)&off.source.eq(s['source'])&off.half_km.eq(25)&off.background.eq(rule)&off.quality.eq('all')].sort_values('scale_km');q=q[np.isfinite(q.offset)]
        if len(q):ax.plot(q.scale_km,q.offset,c=c,marker=marker,ms=4,lw=1.0)
      if key=='C' and s['source']==AT:
        q=off[off.section.eq(key)&off.source.eq(AT)&off.half_km.eq(25)&off.background.eq('equal_flanks')&off.quality.eq('post2021')].sort_values('scale_km');q=q[np.isfinite(q.offset)]
        if len(q):ax.plot(q.scale_km,q.offset,c='#756583',marker='D',ms=3.5,ls='--',lw=.9)
      if key=='C' and s['source']==AT:
        q=off[off.section.eq(key)&off.source.eq(AT)&off.half_km.eq(25)&off.background.eq('equal_flanks')&off.quality.eq('strict')].sort_values('scale_km');q=q[np.isfinite(q.offset)]
        if len(q):ax.plot(q.scale_km,q.offset,c='#B18C55',marker='v',ms=4,ls='--',lw=.9)
      ax.set_title(f'{chr(100+j)}  {s["name"]}');ax.set_xticks([5,10,20]);ax.set_xlabel('Tensor scale (km)');ax.yaxis.set_major_locator(MaxNLocator(5))
      # No line implies insufficient support; the CSV provides the reason.
      for i in (0,1):
        ax=axs[i,j];finite=[np.asarray(l.get_ydata(),float) for l in ax.lines[1:]]
        if not finite:ax.set_ylim(-1,1);ax.text(.5,.5,'Not estimable',transform=ax.transAxes,ha='center',va='center',fontsize=7,color=GREY)
    for row in axs:
      lower=min(ax.get_ylim()[0] for ax in row);upper=max(ax.get_ylim()[1] for ax in row)
      for ax in row:ax.set_ylim(lower,upper)
    axs[0,0].set_ylabel('Signed separation (km)');axs[1,0].set_ylabel('Signed separation (km)')
    h=[Line2D([],[],color=COL[s],marker=m,ms=4,label=NAMES[s]) for s,m in [(PE,'o'),(CH,'s'),(AT,'D')]]
    h +=[Line2D([],[],color=c,marker=m,ms=4,label=l) for c,m,l in [('#8c9893','^','Absolute strain'),('#3B7770','o','Mean flank background'),('#A66A54','s','Higher flank background'),('#756583','D','Taltal events from 2022'),('#B18C55','v','Taltal strict QC')]]
    fig.legend(handles=h,loc='lower center',bbox_to_anchor=(.5,.005),ncol=4,fontsize=6.2,columnspacing=.8,handlelength=1.5);save(fig,out,'Fig04_Separation_sensitivity',dpi)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--input',type=Path,required=True);ap.add_argument('--audit',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--dpi',type=int,default=600);a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True);tmp=None
    if a.input.is_file():
      tmp=tempfile.TemporaryDirectory();root=Path(tmp.name)
      with zipfile.ZipFile(a.input) as z:
        for f in z.infolist():
          if not (root/f.filename).resolve().is_relative_to(root.resolve()):raise ValueError('Unsafe archive path')
        z.extractall(root)
    else:root=a.input
    tr,shape,mask,e,n,t,extent=grid(root);g=pd.read_csv(a.audit/'native_geodetic.csv.gz').sort_values('pixel').reset_index(drop=True);ev=pd.read_csv(a.audit/'native_events.csv.gz',low_memory=False);ev['time']=pd.to_datetime(ev.time,format='mixed',utc=True)
    assert np.array_equal(g.pixel.to_numpy(),np.flatnonzero(mask));assert ev.pixel.isin(g.pixel).all()
    # Verify derived grid coordinates and numerical tensor norm against source.
    ii,jj=np.unravel_index(g.pixel.to_numpy(),shape);assert np.allclose(g.lon,tr.c+(jj+.5)*tr.a) and np.allclose(g.lat,tr.f+(ii+.5)*tr.e)
    for k in SCALES:assert np.allclose(g[f'norm{k}'],np.sqrt(t[k][0][mask]**2+t[k][1][mask]**2+2*t[k][2][mask]**2),equal_nan=True)
    sections=pick_sections(g,ev,a.out);print('Sections:',pd.DataFrame(sections).to_string(index=False),flush=True)
    data,off=corridors(root,g,ev,sections,{k:t[k][:,mask] for k in SCALES},e,n,mask,a.out);d=contrast(g,ev,a.out);print('Contrasts:',d.query("scale==10 and weighting=='pixel'").round(2).to_string(index=False),flush=True)
    figure1(root,g,ev,sections,mask,t,extent,a.out,a.dpi);print('Figure 1',flush=True);figure2(data,a.out,a.dpi);print('Figure 2',flush=True);figure3(d,a.out,a.dpi);figure4(data,off,a.out,a.dpi)
    (a.out/'run.json').write_text(json.dumps({'input':str(a.input),'audit':str(a.audit),'native_pixels':int(mask.sum()),'native_catalogue_records':len(ev),'dpi':a.dpi,'mechanical_model':'Not evaluated; no independently predicted velocities supplied','geodetic_uncertainty':'IQR is spatial dispersion; scale sensitivity is not posterior uncertainty'},indent=2));print('Finished',a.out,flush=True)
if __name__=='__main__':main()
