"""Slab2-oriented regional distributions, native support, fixed 1-degree sectors.
Observational comparison only. All selection uses early records and geometry.
"""
import argparse, importlib.util, json, tempfile, zipfile
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import wasserstein_distance
from pyproj import Transformer
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import TwoSlopeNorm,LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator
spec=importlib.util.spec_from_file_location('joint',Path(__file__).with_name('02_joint_analysis.py'));j=importlib.util.module_from_spec(spec);spec.loader.exec_module(j)
PE,CH,AT,OSC,US=j.PE,j.CH,j.AT,j.OSC,j.US
CUT={PE:2023,CH:2020,AT:2022}; SOURCES=[PE,CH,AT,OSC,US]; CLASSES=['upper_plate','interface','intraslab']
COL=dict(zip(SOURCES,['#3B7770','#756583','#B18C55','#A36E59','#546D82'])); NAME=dict(zip(SOURCES,['Peru','Chile','Atacama','OSC','USGS']))
EDGES=np.arange(-77.5,78,5.); X=(EDGES[:-1]+EDGES[1:])/2; NB=len(X); INK='#303C3C'; GREY='#788482'
CM=LinearSegmentedColormap.from_list('rank',['#6E5D81','#F3F0E8','#3B7770']);CM.set_bad('#E5E7E3')
TX=Transformer.from_crs(4326,'+proj=laea +lat_0=-21 +lon_0=-68 +datum=WGS84 +units=m',always_xy=True)

def hist(x,w=None):return np.histogram(x,EDGES,weights=w)[0].astype(float)
def binid(x):return np.clip(np.searchsorted(EDGES,x,side='right')-1,0,NB-1)
def norm(p):
 p=np.where(np.isfinite(p)&(p>=0),p,0.);return p/p.sum() if p.sum()>0 else np.full(len(p),np.nan)
def quant(p,q=.5):
 p=norm(p)
 if not np.isfinite(p).all():return np.nan
 ix=np.flatnonzero(p>0);c=np.r_[0,np.cumsum(p[ix])];k=min(np.searchsorted(c[1:],q),len(ix)-1);return EDGES[ix[k]]+5*(q-c[k])/p[ix[k]]
def metrics(a,b,ref):
 a,b,ref=map(norm,(a,b,ref));names=['offset','overlap','w1_km','area_w1_km','gain_km','strain_width','seismic_width']
 if not all(np.isfinite(p).all() for p in (a,b,ref)):return dict.fromkeys(names,np.nan)
 # W1 for 5-km discrete bin centres; exact 1-D discrete CDF identity.
 w=5*np.abs(np.cumsum(a-b)[:-1]).sum();w0=5*np.abs(np.cumsum(ref-b)[:-1]).sum()
 return dict(zip(names,[quant(b)-quant(a),np.minimum(a,b).sum(),w,w0,w0-w,quant(a,.9)-quant(a,.1),quant(b,.9)-quant(b,.1)]))
def mass(v,rule):
 a=np.abs(v);l=a[(X<=-50)&np.isfinite(a)];r=a[(X>=50)&np.isfinite(a)]
 if rule=='absolute':return a
 if min(len(l),len(r))<3:return np.full(NB,np.nan)
 return np.maximum(a-(.5*(np.median(l)+np.median(r)) if rule=='equal_flanks' else max(np.median(l),np.median(r))),0)
def local(g,e,lon,lat,az):
 s=dict(lon=float(lon),lat=float(lat),az=float(az));a=g[g.lat.between(lat-1.6,lat+1.6)&g.lon.between(lon-1.6,lon+1.6)].copy();a['x'],a['y']=j.coords(s,a.lon,a.lat);a=a[a.x.abs().lt(77.5)&a.y.abs().le(50)].copy();a['bin']=binid(a.x)
 b=e[e.latitude.between(lat-1.6,lat+1.6)&e.longitude.between(lon-1.6,lon+1.6)].copy();b['x'],b['y']=j.coords(s,b.longitude,b.latitude);b=b[b.x.abs().lt(77.5)&b.y.abs().le(50)].copy();b['bin']=binid(b.x);b['x_grid'],b['y_grid']=j.coords(s,b.pixel_lon,b.pixel_lat)
 c=np.cos(np.deg2rad(az));d=np.sin(np.deg2rad(az))
 for k in (5,10,20):a[f'nn{k}']=c*c*a[f'exx{k}']+d*d*a[f'eyy{k}']-2*c*d*a[f'exy{k}']
 return a,b

def support(a,half):
 c=a[a.y.abs().le(half)];v=hist(c.x)>=3
 for k in (5,10,20):v&=hist(c.loc[np.isfinite(c[f'nn{k}']),'x'])>=3
 return c,v

def screen(g,e,out):
 rows=[]
 for lat in -np.arange(14.5,27,1.):
  for lon in np.arange(-73.,-64.9,.5):
   near=g[g.lat.between(lat-.30,lat+.30)&g.lon.between(lon-.30,lon+.30)].strike.dropna();u=np.mean(np.exp(2j*np.deg2rad(near))) if len(near)>=10 else complex(np.nan,np.nan);az=np.rad2deg(np.angle(u))/2;co=abs(u)
   if not np.isfinite(az) or co<.75 or abs(az)>75:
    rows.extend(dict(sector=int(-lat),lat=lat,lon=lon,source=src,az=az,strike_coherence=co,eligible=False,reason='insufficient_or_variable_strike') for src in CUT);continue
   a,b=local(g,e,lon,lat,az);c,v=support(a,25);w=int(v[X<=-50].sum());ee=int(v[X>=50].sum());geom=v.sum()>=24 and min(w,ee)>=3
   for src in CUT:
    z=b[b.source.eq(src)&b['class'].eq('upper_plate')&b.depth.ge(0)&b.y.abs().le(25)];z=z[v[z.bin]];early=z[z.time.dt.year.lt(CUT[src])];late=z[z.time.dt.year.ge(CUT[src])];occ=np.count_nonzero(hist(early.x));eligible=geom and len(early)>=30 and early.pixel.nunique()>=10 and occ>=5
    rows.append(dict(sector=int(-lat),lat=lat,lon=lon,source=src,az=az,strike_coherence=co,valid_bins=int(v.sum()),west_bins=w,east_bins=ee,early_records=len(early),early_pixels=early.pixel.nunique(),early_bins=occ,late_records=len(late),eligible=eligible,reason='eligible' if eligible else ('geodesy' if not geom else 'early_seismic_support')))
 r=pd.DataFrame(rows);r['selected']=False
 for _,q in r[r.eligible].groupby(['source','sector']):
  ix=q.sort_values(['early_bins','early_pixels','valid_bins','strike_coherence','lon'],ascending=[False,False,False,False,True]).index[0];r.loc[ix,'selected']=True
 # Freeze legacy IDs by geometry and source; preserve the complete screen.
 registry=pd.read_csv(Path(__file__).with_name('previous_P_registry.csv')).dropna(subset=['source'])
 s=r[r.selected].copy();s=s.merge(registry[['id','source','lat','lon']],on=['source','lat','lon'],how='left',validate='one_to_one')
 if s.id.isna().any() or set(s.id)!=set(registry.id):raise RuntimeError('Screen differs from frozen V15 registry; inspect before assigning IDs.')
 r['originally_selected']=r.selected
 s.sort_values(['sector','source']).to_csv(out/'systematic_original_eligible_sections.csv',index=False)
 s=s[s.id.ne('P01')].sort_values(['sector','source']).copy()
 r['selected']=r.set_index(['source','lat','lon']).index.isin(s.set_index(['source','lat','lon']).index)
 r.to_csv(out/'systematic_candidate_screen.csv',index=False);s.to_csv(out/'systematic_sections.csv',index=False);return s

def maxc(q):
 m=q.loc[q.mt.eq('ML'),'mag'].dropna().to_numpy()
 if len(m)<100:return np.nan,len(m)
 u,n=np.unique(np.rint(10*m).astype(int),return_counts=True);return float(u[np.argmax(n)]/10+.2),len(m)
def quarter(z,v,pg,ref,src):
 years={PE:(2023,2024),CH:(2020,2021),AT:(2022,2024)};y0,y1=years[src];tt=z.time.dt.year*4+(z.time.dt.month-1)//3
 # Last Atacama quarter is partial; retain only quarters through Feb 2024 (last occupied quarter), including zeros.
 end=y1*4+(0 if src==AT else 3);h=np.array([hist(z.loc[tt.eq(k),'x']) for k in range(y0*4,end+1)]);h[:,~v]=0;n=int((h.sum(1)>0).sum())
 if n<6 or len(z)<30:return (np.nan,)*4+(n,)
 rng=np.random.default_rng(20261213);draw=h[rng.integers(len(h),size=(399,len(h)))].sum(1);vv=[]
 for p in draw:
  if p.sum()>=10 and np.count_nonzero(p)>=3:
   m=metrics(pg,p,ref);vv.append([m['offset'],m['gain_km']])
 if len(vv)<100:return (np.nan,)*4+(n,)
 lo,hi=np.quantile(vv,[.025,.975],axis=0);return lo[0],hi[0],lo[1],hi[1],n

def calculate(g,e,sel,out):
 rows=[];profiles=[];mcrows=[]
 for s in sel.itertuples(index=False):
  a,b=local(g,e,s.lon,s.lat,s.az);b=b[b.source.eq(s.source)&b['class'].eq('upper_plate')&b.depth.ge(0)].copy();_,v0=support(a,25);early=b[b.time.dt.year.lt(CUT[s.source])&b.y.abs().le(25)];early=early[v0[early.bin]];mc,nmc=maxc(early);mcrows.append(dict(id=s.id,source=s.source,early_ML=nmc,turnover_plus_0_2=mc))
  for half in (15,25,50):
   c,v=support(a,half)
   if v.sum()<24 or min(v[X<=-50].sum(),v[X>=50].sum())<3:continue
   ref=hist(c.x,c.area);ref[~v]=0;z=b[b.y.abs().le(half)].copy();z=z[v[z.bin]]
   for k in (5,10,20):
    normal=c.groupby('bin')[f'nn{k}'].median().reindex(range(NB)).to_numpy();normal[~v]=np.nan
    for rule in ('absolute','equal_flanks','higher_flank'):
     pg=mass(normal,rule)*ref
     for period in ('early','late'):
      q=z[z.time.dt.year.lt(CUT[s.source]) if period=='early' else z.time.dt.year.ge(CUT[s.source])];pols={'all':q,'ML_ge_2.5':q[q.mt.eq('ML')&q.mag.ge(2.5)]}
      if np.isfinite(mc):pols['ML_ge_turnover']=q[q.mt.eq('ML')&q.mag.ge(mc)]
      if s.source==AT:pols['strict_location']=q[q.qc_atacama.eq(True)]
      for pol,qq in pols.items():
       for wt in ('record','pixel','pixel_day'):
        # Pixel-centre coordinate for unique pixels/days, rather than arbitrary first event location.
        if wt=='record':zz=qq;h=hist(zz.x)
        else:
         zz=qq[qq.x_grid.abs().lt(77.5)&qq.y_grid.abs().le(half)].drop_duplicates(['pixel']+(['day'] if wt=='pixel_day' else []));zz=zz[v[binid(zz.x_grid)]];h=hist(zz.x_grid)
        h[~v]=0;ok=h.sum()>=10 and np.count_nonzero(h)>=3 and zz.pixel.nunique()>=5;mm=metrics(pg,h,ref) if ok else metrics(pg,np.zeros(NB),ref);lo=hi=gl=gh=np.nan;nq=0
        if (half,k,rule,period,pol,wt)==(25,10,'absolute','late','all','record') and ok:lo,hi,gl,gh,nq=quarter(qq,v,pg,ref,s.source)
        rows.append(dict(id=s.id,source=s.source,sector=s.sector,lat=s.lat,lon=s.lon,az=s.az,half_km=half,scale=k,rule=rule,period=period,policy=pol,weight=wt,records=len(qq),weighted_count=int(h.sum()),pixels=zz.pixel.nunique(),valid_bins=int(v.sum()),median_geo=quant(pg),median_seis=quant(h) if ok else np.nan,quarter_low=lo,quarter_high=hi,gain_low=gl,gain_high=gh,quarters=nq,**mm))
        if (half,k,rule,period,pol,wt)==(25,10,'absolute','late','all','record'):
         aa,bb,rr=map(norm,(pg,h if ok else np.zeros(NB),ref));profiles.extend(dict(id=s.id,x=x,valid=bool(co),normal_strain=val,strain_mass=p,seismic_mass=q0,area_mass=r0) for x,co,val,p,q0,r0 in zip(X,v,normal,aa,bb,rr))
  print('Regional corridor',s.id,NAME[s.source],s.sector,flush=True)
 d=pd.DataFrame(rows);p=pd.DataFrame(profiles);d.to_csv(out/'systematic_distribution_metrics.csv',index=False);p.to_csv(out/'systematic_profiles.csv',index=False);pd.DataFrame(mcrows).to_csv(out/'magnitude_turnover_diagnostic.csv',index=False);return d,p

def area_analysis(g,e,out):
 g=g.copy();g['sector']=np.floor(-g.lat).astype(int);g['slabbin']=np.floor(g.slab/25);xx,yy=TX.transform(g.lon.to_numpy(),g.lat.to_numpy());g['bx']=np.floor(xx/25000);g['by']=np.floor(yy/25000)
 full=g.groupby('sector').agg(pixels=('pixel','size'),area_weight=('area','sum'),median_norm10=('norm10','median'),q25_norm10=('norm10',lambda a:a.quantile(.25)),q75_norm10=('norm10',lambda a:a.quantile(.75)),short10=('short10','median'),ext10=('ext10','median'),shear10=('shear10','median')).reset_index();full['area_km2_approx']=full.area_weight*.02**2*111.132*111.320;full.to_csv(out/'full_geodetic_sector_summary.csv',index=False)
 e=e.merge(g[['pixel','sector','slabbin','area','bx','by']+[f'{m}{k}' for k in (5,10,20) for m in ('norm','short','ext','shear')]],on='pixel',validate='many_to_one');e.groupby(['source','sector','class']).agg(records=('pixel','size'),pixels=('pixel','nunique')).reset_index().to_csv(out/'sector_event_support.csv',index=False);rows=[]
 for src in SOURCES:
  b=e[e.source.eq(src)&e.depth.between(0,700,inclusive='left')].copy();b=b[b['class'].isin(CLASSES)] if src in CUT else b.assign(**{'class':'unclassified'})
  for k in (5,10,20):
   for metric in ('norm','short','ext','shear'):
    col=f'{metric}{k}';parts=[]
    for (sec,sb),a in b.groupby(['sector','slabbin']):
     # Full native-area reference in matching latitude/slab-depth strata;
     # not the same event pixels (which makes unclassified ranks tautological).
     u=g.loc[g.sector.eq(sec)&g.slabbin.eq(sb),['pixel','area',col]].dropna()
     if len(u)<10:continue
     w=u.groupby(col).area.sum().sort_index();r=(w.cumsum()-.5*w)/w.sum();a=a.copy();a['rank']=100*(a[col].map(r)-.5);parts.append(a)
    if not parts:continue
    a=pd.concat(parts,ignore_index=True);pols=[('all',a),('ML_ge_2.5',a[a.mt.eq('ML')&a.mag.ge(2.5)])]+([('strict_location',a[a.qc_atacama.eq(True)])] if src==AT else [])
    for pol,pp in pols:
     for (sec,cl),q in pp.groupby(['sector','class']):
      for wt in ('pixel','pixel_day','record'):
       u=q if wt=='record' else q.drop_duplicates(['pixel']+(['day'] if wt=='pixel_day' else []));u=u.dropna(subset=['rank']);npix=u.pixel.nunique();lo=hi=np.nan;nb=0;val=np.nan
       if npix>=10:
        val=u['rank'].mean();blocks=u.groupby(['bx','by'])['rank'].agg(['sum','count']);nb=len(blocks)
        if wt=='pixel' and nb>=8:
         rr=np.random.default_rng(20261213);ix=rr.integers(nb,size=(399,nb));dist=blocks['sum'].to_numpy()[ix].sum(1)/blocks['count'].to_numpy()[ix].sum(1);lo,hi=np.quantile(dist,[.025,.975])
       rows.append(dict(source=src,sector=sec,classification=cl,scale=k,metric=metric,policy=pol,weight=wt,reference='full_native_area_within_latitude_slab_stratum',records=len(q),pixels=npix,departure_pp=val,block_low=lo,block_high=hi,blocks25=nb))
  print('Sector analysis',NAME[src],flush=True)
 d=pd.DataFrame(rows);d.to_csv(out/'sector_tectonic_rank.csv',index=False);return d,full

def figures(g,s,d,p,area,full,mask,t,ext,out,dpi):
 m=d.query("half_km==25 and scale==10 and rule=='absolute' and policy=='all' and weight=='record'");early=m[m.period.eq('early')].set_index('id');late=m[m.period.eq('late')].set_index('id');keys=list(s.id)
 fig=plt.figure(figsize=(183/25.4,6.1));ma=fig.add_axes([.07,.20,.29,.72]);ax=fig.add_axes([.52,.20,.23,.72]);bx=fig.add_axes([.80,.20,.17,.72],sharey=ax)
 mag=np.sqrt(t[10][0]**2+t[10][1]**2+2*t[10][2]**2);mag[~mask]=np.nan;im=ma.imshow(mag,extent=ext,origin='upper',cmap=j.CM,vmin=0,vmax=150,interpolation='nearest',rasterized=True);j.frame(ma,(g.lon.min()-.25,g.lon.max()+.25,g.lat.min()-.25,g.lat.max()+.25));ma.set_title('a  Regional corridors');ax.axvline(0,color=GREY,lw=.65,ls='--');bx.axvline(0,color=GREY,lw=.65,ls='--');summ=[]
 for i,r in enumerate(s.itertuples(index=False)):
  c=COL[r.source];ss=dict(lon=r.lon,lat=r.lat,az=r.az);lo,la=j.forward(ss,[-77.5,77.5],[0,0]);ma.plot(lo,la,color='white',lw=2.1,zorder=2);ma.plot(lo,la,color=c,lw=1.15,zorder=3);ma.annotate(r.id,(r.lon,r.lat),xytext=(3,(-9 if r.source==CH and ((s.lon==r.lon)&(s.lat==r.lat)).sum()>1 else 4)),textcoords='offset points',fontsize=5.8,color=INK,bbox=dict(fc='white',ec='none',pad=.25),zorder=5)
  q=late.loc[r.id] if r.id in late.index else None;v=d[(d.id.eq(r.id))&d.period.eq('late')&d.policy.eq('all')].offset.dropna();v2=d[(d.id.eq(r.id))&d.period.eq('late')&d.policy.eq('all')].gain_km.dropna()
  if len(v):ax.hlines(i,v.min(),v.max(),color=c,lw=3,alpha=.35)
  if len(v2):bx.hlines(i,v2.min(),v2.max(),color=c,lw=3,alpha=.35)
  if r.id in early.index and np.isfinite(early.loc[r.id,'offset']):ax.scatter(early.loc[r.id,'offset'],i-.13,s=23,facecolor='white',edgecolor=c,lw=.85,zorder=4)
  if q is not None and np.isfinite(q.offset):
   ax.scatter(q.offset,i+.13,s=25,marker='s',color=c,zorder=4);bx.scatter(q.gain_km,i,s=25,marker='s',color=c,zorder=4)
   if np.isfinite(q.quarter_low+q.quarter_high):ax.hlines(i+.13,q.quarter_low,q.quarter_high,color=c,lw=.9,zorder=3)
   if np.isfinite(q.gain_low+q.gain_high):bx.hlines(i,q.gain_low,q.gain_high,color=c,lw=.9,zorder=3)
   xx,yy=j.forward(ss,[q.median_geo,q.median_seis],[0,0]);ma.plot(xx,yy,color=INK,lw=1.3,zorder=4);ma.scatter(xx[:1],yy[:1],s=13,facecolor='white',edgecolor=INK,zorder=5,lw=.7);ma.scatter(xx[1:],yy[1:],s=14,marker='s',color=c,edgecolor='white',lw=.4,zorder=5)
  summ.append(dict(id=r.id,source=r.source,sector=r.sector,lat=r.lat,late_offset=q.offset if q is not None else np.nan,late_gain=q.gain_km if q is not None else np.nan,late_overlap=q.overlap if q is not None else np.nan,late_records=q.records if q is not None else 0,late_sensitivity_n=len(v),late_offset_min=v.min() if len(v) else np.nan,late_offset_max=v.max() if len(v) else np.nan,sign_persistence=max((v>0).mean(),(v<0).mean()) if len(v) else np.nan))
 pd.DataFrame(summ).to_csv(out/'systematic_main_summary.csv',index=False);ax.set_yticks(range(len(keys)),[f'{r.id} {abs(r.lat):g}°S · {NAME[r.source]}' for r in s.itertuples()],fontsize=6.2);ax.set_ylim(len(keys)-.5,-.5);bx.tick_params(axis='y',left=False,labelleft=False);ax.set_title('b  Median separation');bx.set_title('c  Gain vs area');ax.set_xlabel('Signed distance (km)');bx.set_xlabel('W₁ gain (km)')
 for a in (ax,bx):a.grid(axis='x',color='#E1E6E2',lw=.5);a.set_axisbelow(True);a.xaxis.set_major_locator(MaxNLocator(4))
 ca=fig.add_axes([.08,.14,.26,.012]);fig.colorbar(im,cax=ca,orientation='horizontal',extend='max',ticks=[0,50,100,150],label='Strain norm (nstrain/yr)');h=[Line2D([],[],marker='o',mfc='white',mec=INK,ls='',label='Early',ms=4),Line2D([],[],marker='s',color=INK,ls='',label='Later',ms=4),Line2D([],[],color=GREY,lw=3,alpha=.4,label='Sensitivity range'),Line2D([],[],color=GREY,lw=.8,label='Quarter resampling (95%)')]+[Line2D([],[],color=COL[z],lw=2,label=NAME[z]) for z in CUT];fig.legend(handles=h,loc='lower center',bbox_to_anchor=(.5,.014),ncol=4,fontsize=6.2);j.save(fig,out,'Fig05_Systematic_regional_partitioning',dpi)
 nr=int(np.ceil(len(keys)/3));fig,axs=plt.subplots(nr,3,figsize=(183/25.4,max(3,2.05*nr)),squeeze=False,sharex=True);fig.subplots_adjust(left=.085,right=.98,top=.96,bottom=.16 if nr<=2 else .11,wspace=.34,hspace=.48)
 for a,r in zip(axs.flat,s.itertuples(index=False)):
  q=p[p.id.eq(r.id)].sort_values('x');a.set_title(f'{r.id} · {abs(r.lat):g}°S · {NAME[r.source]}',fontsize=7.1);a.axvline(0,color=GREY,lw=.5,ls=':');a.grid(axis='y',color='#E2E6E3',lw=.45);a.set_axisbelow(True);a.set_xlim(-77.5,77.5);a.set_xticks([-75,-25,25,75]);a.yaxis.set_major_locator(MaxNLocator(3))
  if len(q):
   for field,col,ls in [('area_mass','#9DA8A0',':'),('strain_mass','#3B7770','-'),('seismic_mass','#A66A54','--')]:a.stairs(q[field].where(q.valid).to_numpy(),EDGES,color=col,ls=ls,lw=1.2)
   for x in q.loc[~q.valid,'x']:a.axvspan(x-2.5,x+2.5,color='#E3E6E2',lw=0,zorder=0)
  a.set_ylim(bottom=0)
 for a in list(axs.flat)[len(keys):]:a.set_axis_off()
 for a in axs[:,0]:a.set_ylabel('Mass per 5 km')
 fig.supxlabel('Cross-strike distance (km; positive generally eastward)',y=.06 if nr>2 else .09,fontsize=7);fig.legend(handles=[Line2D([],[],color=c,ls=ls,label=l) for c,ls,l in [('#9DA8A0',':','Native area'),('#3B7770','-','Area × absolute normal strain'),('#A66A54','--','Later upper-plate records')]],loc='lower center',ncol=3,bbox_to_anchor=(.5,.006),fontsize=6.6);j.save(fig,out,'Fig06_Systematic_transverse_distributions',dpi)
 main=area.query("scale==10 and metric=='norm' and policy=='all' and weight=='pixel'");secs=sorted(full.sector.astype(int).unique());fig=plt.figure(figsize=(183/25.4,6.7));gs=fig.add_gridspec(2,3,left=.11,right=.98,top=.94,bottom=.18,wspace=.24,hspace=.36)
 for i,src in enumerate(SOURCES):
  a=fig.add_subplot(gs[i//3,i%3]);cl=CLASSES if src in CUT else ['unclassified'];mat=np.full((len(secs),len(cl)),np.nan)
  for r in main[main.source.eq(src)].itertuples():
   if r.sector in secs and r.classification in cl:mat[secs.index(r.sector),cl.index(r.classification)]=r.departure_pp
  im=a.imshow(mat,aspect='auto',cmap=CM,norm=TwoSlopeNorm(vmin=-30,vcenter=0,vmax=30));a.set_title(f'{chr(97+i)}  {NAME[src]}');a.set_xticks(range(len(cl)),['Upper','Interface','Intraslab'] if src in CUT else ['Unclassified']);a.set_yticks(range(len(secs)),[f'{x}–{x+1}°S' for x in secs]);a.tick_params(length=0,labelleft=(i%3==0),labelsize=6)
  for y0 in range(len(secs)):
   for x0 in range(len(cl)):
    val=mat[y0,x0]
    if np.isfinite(val):a.text(x0,y0,f'{val:+.1f}',ha='center',va='center',fontsize=5.9,color='white' if abs(val)>20 else INK)
  for sp in a.spines.values():sp.set_visible(False)
 a=fig.add_subplot(gs[1,2]);v=full.sort_values('sector');y=np.arange(len(v));a.fill_betweenx(y,v.q25_norm10.to_numpy(),v.q75_norm10.to_numpy(),color='#B9CDC2',alpha=.65);a.plot(v.median_norm10,y,color='#3B7770',lw=1.4,marker='o',ms=2.6);a.set_ylim(len(v)-.5,-.5);a.set_yticks(y,[]);a.set_title('f  Geodetic field');a.set_xlabel('Norm (nstrain/yr)');a.grid(axis='x',color='#E2E6E3',lw=.45)
 ca=fig.add_axes([.25,.075,.50,.015]);fig.colorbar(im,cax=ca,orientation='horizontal',extend='both',ticks=[-30,-15,0,15,30],label='Native-area strain rank departure (pp)');j.save(fig,out,'Fig07_Sector_tectonic_partitioning',dpi)

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,required=True);p.add_argument('--audit',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--dpi',type=int,default=600);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);tmp=None
 if a.input.is_file():
  tmp=tempfile.TemporaryDirectory();root=Path(tmp.name)
  with zipfile.ZipFile(a.input) as z:
   for f in z.infolist():
    if not (root/f.filename).resolve().is_relative_to(root.resolve()):raise ValueError('Unsafe archive path')
   z.extractall(root)
 else:root=a.input
 tr,shape,mask,ve,vn,t,ext=j.grid(root);g=pd.read_csv(a.audit/'native_geodetic.csv.gz').sort_values('pixel').reset_index(drop=True);assert np.array_equal(g.pixel,np.flatnonzero(mask));e=pd.read_csv(a.audit/'native_events.csv.gz',low_memory=False);e.time=pd.to_datetime(e.time,format='mixed',utc=True);e['day']=e.time.dt.floor('D');e['mag']=pd.to_numeric(e.magnitude_reported,errors='coerce');e['mt']=e.magnitude_type_reported.fillna('UNKNOWN').str.upper();assert e.pixel.isin(g.pixel).all()
 g['strike']=j.sample(j.file(root,'sam_slab2_str*.grd'),g.lon,g.lat,True)
 for k in (5,10,20):
  for name,v in zip(('exx','eyy','exy'),t[k][:,mask]):g[f'{name}{k}']=v
 e=e.merge(g[['pixel','lon','lat']].rename(columns={'lon':'pixel_lon','lat':'pixel_lat'}),on='pixel',validate='many_to_one')
 s=screen(g,e,a.out);print('Selected',len(s),flush=True)
 if s.empty:raise RuntimeError('No eligible corridor; inspect candidate audit')
 # Keep the complete originally eligible sample as an audit (including excluded P01).
 archive=a.out/'original_eligible_reference';archive.mkdir(exist_ok=True)
 all_s=pd.read_csv(a.out/'systematic_original_eligible_sections.csv');d0,pr0=calculate(g,e,all_s,archive)
 d=d0[d0.id.isin(s.id)].copy();pr=pr0[pr0.id.isin(s.id)].copy()
 d.to_csv(a.out/'systematic_distribution_metrics.csv',index=False);pr.to_csv(a.out/'systematic_profiles.csv',index=False)
 mc=pd.read_csv(archive/'magnitude_turnover_diagnostic.csv');mc[mc.id.isin(s.id)].to_csv(a.out/'magnitude_turnover_diagnostic.csv',index=False)
 area,full=area_analysis(g,e,a.out);figures(g,s,d,pr,area,full,mask,t,ext,a.out,a.dpi)
 (a.out/'interpretation_gate.json').write_text(json.dumps({'mechanical_attribution':'NOT_EVALUATED: epoch/frame-matched independent predicted velocities and matched derivative operator/covariance absent','moho':'NOT_AVAILABLE; upper plate is not synonymous with crust','completeness':'ML threshold sensitivities and turnover only; no detectability or rates inferred','selection':'early support for original screen; P01 omitted from selected presentation by author; full screening retained; retrospective; shared fixed geodesy','orientation':'Slab2 local axial strike, not trench distance','area_reference':'full native area in matched 1-degree latitude and 25-km slab-depth strata; detection not modeled','main_estimand':'area times absolute median normal strain per bin versus upper-plate mass, common native support','sensitivity':'ranges not confidence intervals; temporal interval conditional on geodesy','n_selected':len(s),'n_configurations':len(d)},indent=2));print('SYSTEMATIC COMPLETE',a.out,flush=True)
if __name__=='__main__':main()
