"""Individual publication profiles, derived from audited native observations.
No earthquake pooling in quantitative comparisons; magnitude is reported M, not intensity.
Run after 07, or pass --sections to use a verified registry. --profiles P14 gives one plate.
"""
from pathlib import Path
import argparse, importlib.util, tempfile, zipfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, ScalarFormatter
sp=importlib.util.spec_from_file_location('interior',Path(__file__).with_name('07_interior_volcanic.py'));iv=importlib.util.module_from_spec(sp);sp.loader.exec_module(iv)
st,j=iv.st,iv.j
X,EDGES,NB=st.X,st.EDGES,st.NB
INK='#303C3C'; TEAL='#356D68'; CLAY='#AC735E'; PLUM='#746582'; GOLD='#B39A65'; BLUE='#526E82'; GREY='#9BA59E'; PALE='#E4E8E3'
REGS=iv.REGS; RC={'upper_plate':CLAY,'interface':TEAL,'intraslab':PLUM,'unclassified':BLUE}
MARK={j.PE:'v',j.CH:'o',j.AT:'s',j.OSC:'D',j.US:'^'}
SCALE=[(5,PLUM,':'),(10,TEAL,'-'),(20,CLAY,'--')]
# Point AREA in typographic points squared. Unknown is shown as a hollow small symbol.
MAG=[(5,'M < 2.5'),(14,'2.5–<4'),(32,'4–<5'),(70,'≥5')]
def mag_size(q):
 m=pd.to_numeric(q.mag,errors='coerce').to_numpy(float)
 return np.where(np.isfinite(m),np.select([m<2.5,m<4,m<5],[5.,14.,32.],default=70.),8.)

def weighted_stats(v,w):
 q=iv.wq(np.asarray(v,float),np.asarray(w,float));return np.asarray(q,float)

def stats_by_bin(a,fields,valid):
 rows=[]
 for i,x in enumerate(X):
  sub=a[a.bin.eq(i)];row=dict(x=x,valid=bool(valid[i]),pixels=len(sub),area_km2=float(sub.area.sum()*.02**2*111.132*111.320))
  for field in fields:
   vals=weighted_stats(sub[field],sub.area) if valid[i] and sub[field].notna().sum()>=3 else np.full(3,np.nan)
   row.update({field+'_q25':vals[0],field:vals[1],field+'_q75':vals[2]})
  rows.append(row)
 return pd.DataFrame(rows)

def prep(root,audit):
 tr,shape,mask,ve,vn,t,extent=j.grid(root)
 g=pd.read_csv(audit/'native_geodetic.csv.gz').sort_values('pixel').reset_index(drop=True)
 if not np.array_equal(g.pixel,np.flatnonzero(mask)):raise ValueError('Native mask differs from audited grid')
 g['ve']=ve[mask];g['vn']=vn[mask]
 for k in (5,10,20):
  for name,val in zip(('exx','eyy','exy'),t[k][:,mask]):g[f'{name}{k}']=val
 e=pd.read_csv(audit/'native_events.csv.gz',low_memory=False);e.time=pd.to_datetime(e.time,format='mixed',utc=True);e['mag']=pd.to_numeric(e.magnitude_reported,errors='coerce');e['mt']=e.magnitude_type_reported.fillna('UNKNOWN').str.upper();e['day']=e.time.dt.floor('D')
 if not e.pixel.isin(g.pixel).all():raise ValueError('Events outside native audited support')
 e=e.merge(g[['pixel','lon','lat']].rename(columns={'lon':'pixel_lon','lat':'pixel_lat'}),on='pixel',validate='many_to_one')
 return g,e

def distribution(a,z,valid):
 # Same transverse bins and area weights as the previous regional indicator.
 # Area-weighted median |normal strain| is distinct from excess strain above flanks.
 ref=st.hist(a.x,a.area);ref[~valid]=0;nn=a.groupby('bin').nn10.median().reindex(range(NB)).to_numpy();nn[~valid]=np.nan
 pg=st.mass(nn,'absolute')*ref;pg_ex=st.mass(nn,'equal_flanks')*ref
 geo_ok=valid.sum()>=24 and min(valid[X<=-50].sum(),valid[X>=50].sum())>=3
 rows=[];metrics=[]
 for src in st.SOURCES:
  for reg in REGS:
   q=z[z.source.eq(src)&z['class'].eq(reg)]
   h=st.hist(q.x);h[~valid]=0;ok=geo_ok and h.sum()>=10 and np.count_nonzero(h)>=3 and q.pixel.nunique()>=5
   if ok: m=st.metrics(pg,h,ref);mex=st.metrics(pg_ex,h,ref)
   else:m=st.metrics(pg,np.zeros(NB),ref);mex=st.metrics(pg_ex,np.zeros(NB),ref)
   metrics.append(dict(source=src,regime=reg,records=int(h.sum()),pixels=q.pixel.nunique(),occupied_bins=int(np.count_nonzero(h)),bilateral=bool(geo_ok),estimable=bool(ok),**m,excess_offset=mex['offset'],excess_gain=mex['gain_km']))
   for x,v,pr,pa,pe,ps,n in zip(X,valid,st.norm(pg),st.norm(ref),st.norm(pg_ex),st.norm(h) if ok else np.full(NB,np.nan),h):
    rows.append(dict(source=src,regime=reg,x=x,valid=bool(v),strain_mass=pr if v else np.nan,area_mass=pa if v else np.nan,excess_mass=pe if v else np.nan,seismic_mass=ps if v else np.nan,record_count=int(n)))
 return pd.DataFrame(rows),pd.DataFrame(metrics)

def draw_events(ax,z,slab,unc,depth_max,shallow=False):
 ax.fill_between(X,np.maximum(0,slab-unc),slab+unc,color='#CED9DC',alpha=.82,lw=0,zorder=0)
 ax.plot(X,slab,color=BLUE,lw=1.1,zorder=1)
 for reg in ('intraslab','interface','unclassified','upper_plate'):
  for src in st.SOURCES:
   q=z[z.source.eq(src)&z['class'].eq(reg)&z.depth.le(depth_max)].copy().sort_values('mag',na_position='first')
   if not len(q):continue
   known=q.mag.notna();a=q[known];b=q[~known]
   if len(a):
    kw={'facecolors':'none','edgecolors':RC[reg],'linewidths':.55} if src in (j.OSC,j.US) else {'color':RC[reg],'linewidths':.15,'edgecolors':RC[reg]}
    ax.scatter(a.x,a.depth,s=mag_size(a),marker=MARK[src],alpha=.30 if reg=='intraslab' and not shallow else .72,zorder=3 if reg=='upper_plate' else 2,rasterized=True,**kw)
   if len(b):ax.scatter(b.x,b.depth,s=8,marker=MARK[src],facecolors='none',edgecolors='#858C87',linewidths=.5,alpha=.7,rasterized=True,zorder=2)
 ax.set_ylim(depth_max,0);ax.set_ylabel('Depth (km)');ax.yaxis.set_major_locator(MaxNLocator(4))

def base_axis(ax,title,ylabel='',valid=None):
 ax.set_title(title,loc='left',fontsize=8.4,pad=4);ax.set_xlim(-77.5,77.5);ax.set_xticks([-75,-50,-25,0,25,50,75]);ax.grid(axis='y',color='#E3E7E3',lw=.5);ax.set_axisbelow(True);ax.axvline(0,color=GREY,lw=.7,ls=':',zorder=0);ax.set_ylabel(ylabel);ax.yaxis.set_major_locator(MaxNLocator(4));ax.tick_params(labelsize=7)
 if valid is not None:
  for x in X[~valid]:ax.axvspan(x-2.5,x+2.5,color=PALE,lw=0,zorder=0)

def dist_plot(ax,d,m,src):
 q=d[d.source.eq(src)];label=st.NAME[src]
 if q.empty:return
 common=q[q.regime.eq(REGS[0])].sort_values('x')
 for field,color,ls in [('area_mass',GREY,':'),('strain_mass',TEAL,'-'),('excess_mass',TEAL,'--')]:
  if common[field].notna().any():ax.stairs(common[field].to_numpy(float),EDGES,color=color,ls=ls,lw=1.0)
 for reg in REGS:
  b=q[q.regime.eq(reg)].sort_values('x');r=m[(m.source==src)&(m.regime==reg)].iloc[0]
  if r.estimable:ax.stairs(b.seismic_mass.to_numpy(float),EDGES,color=RC[reg],ls='-' if reg!='interface' else '-.',lw=1.2)
  elif r.records:
   xx=b.loc[b.record_count.gt(0),'x'];ax.plot(xx,np.full(len(xx),.025),'|',color=RC[reg],ms=4,transform=ax.get_xaxis_transform())
 ax.set_ylim(bottom=0)

def make_plate(root,g,e,s,out,dpi):
 a,b=st.local(g,e,float(s.lon),float(s.lat),float(s.az));a,valid=st.support(a,25);z=b[b.y.abs().le(25)&b.depth.ge(0)&b['class'].isin(REGS)].copy();z=z[valid[z.bin]].copy()
 ang=np.deg2rad(s.az);a=a.copy();a['velocity_normal']=np.cos(ang)*a.ve-np.sin(ang)*a.vn;a['velocity_parallel']=np.sin(ang)*a.ve+np.cos(ang)*a.vn
 p=stats_by_bin(a,['velocity_normal','velocity_parallel','nn5','nn10','nn20','dilat10','shear10'],valid)
 xx,yy=j.forward(dict(lon=s.lon,lat=s.lat,az=s.az),X,np.zeros(NB));p['elevation']=j.sample(j.file(root,'DEM_FULL_RECTANGLE_UNMASKED_GEOREFERENCED.tif'),xx,yy)/1000.;p['slab']=-j.sample(j.file(root,'sam_slab2_dep*.grd'),xx,yy,True);p['slab_unc']=j.sample(j.file(root,'sam_slab2_unc*.grd'),xx,yy,True);p['nominal_area_ratio']=p.area_km2/(5*50) # centroid assignment may exceed unity; not a coverage percentage
 d,m=distribution(a,z,valid);p.to_csv(out/f'{s.id}_profile.csv',index=False);d.to_csv(out/f'{s.id}_distributions.csv',index=False);m.to_csv(out/f'{s.id}_metrics.csv',index=False)
 # Per-source depth distributions, never treat projected deep events as cortical/volcanic events.
 z[['source','class','longitude','latitude','depth','slab','slab_unc','time','mag','mt','pixel','x','y']].to_csv(out/f'{s.id}_hypocentres.csv.gz',index=False,compression='gzip')
 # Profile plates are rendered individually; all 14 rows are not compressed into one plot.
 fig=plt.figure(figsize=(183/25.4,10.0));gs=fig.add_gridspec(8,2,height_ratios=[.95,.16,1.,.16,1.18,.17,1.85,1.10],left=.11,right=.975,top=.925,bottom=.19,wspace=.34,hspace=.33)
 axes=[fig.add_subplot(gs[i,jj]) for i in (0,2,4,6,7) for jj in (0,1)]
 A,B,C,D,E,F,G,H,I,J=axes
 for ax,title,ylabel in [(A,'a  Topographic profile','Elevation (km)'),(B,'b  Geodetic support','Native pixel centres'),(C,'c  Normal velocity',r'$v_n$ (mm yr$^{-1}$)'),(D,'d  Parallel velocity',r'$v_t$ (mm yr$^{-1}$)'),(E,'e  Normal strain',r'nstrain yr$^{-1}$'),(F,'f  Tensor invariants',r'nstrain yr$^{-1}$'),(G,'g  All supported depths','Depth (km)'),(H,'h  Shallow depth window','Depth (km)')]:base_axis(ax,title,ylabel,valid if ax in (C,D,E,F) else None)
 A.fill_between(X,0,p.elevation.to_numpy(float),color='#D9D3C4');A.plot(X,p.elevation,color='#807C70',lw=.85);A.set_ylim(bottom=min(0,np.nanmin(p.elevation)))
 # A projected volcano centre is shown only if it lies within the actual swath.
 centres=pd.DataFrame(iv.VOLC,columns=['name','lon','lat','gvp_id']);cx,cy=j.coords(dict(lon=s.lon,lat=s.lat,az=s.az),centres.lon,centres.lat)
 for i,k in enumerate(centres.itertuples()):
  if abs(cx[i])<77.5 and abs(cy[i])<=25:
   el=j.sample(j.file(root,'DEM_FULL_RECTANGLE_UNMASKED_GEOREFERENCED.tif'),np.array([k.lon]),np.array([k.lat]))[0]/1000
   if np.isfinite(el):A.scatter(cx[i],el,marker='^',color=GOLD,edgecolor=INK,lw=.5,s=25,zorder=4)
 B.bar(X,p.pixels,width=4.5,color=np.where(valid,'#759D91','#CDD4CD'),edgecolor='none');B.axhline(3,color=GREY,ls='--',lw=.65);B.set_ylim(0,max(5,p.pixels.max()*1.12))
 for ax,field,col in [(C,'velocity_normal',TEAL),(D,'velocity_parallel',BLUE)]:
  ax.fill_between(X,p[field+'_q25'].to_numpy(float),p[field+'_q75'].to_numpy(float),color=col,alpha=.16,lw=0);ax.plot(X,p[field],color=col,lw=1.45);ax.yaxis.set_major_formatter(ScalarFormatter(useOffset=False))
 E.axhline(0,color=GREY,lw=.65);E.fill_between(X,p.nn10_q25.to_numpy(float),p.nn10_q75.to_numpy(float),color=TEAL,alpha=.13,lw=0)
 for k,c,ls in SCALE:E.plot(X,p[f'nn{k}'],color=c,ls=ls,lw=1.35)
 F.axhline(0,color=GREY,lw=.65);F.plot(X,p.dilat10,color=CLAY,lw=1.35);F.plot(X,p.shear10,color=PLUM,lw=1.3,ls='--')
 # Every event is preserved in the table. Shallow panel uses a fixed 0–60 km window, not an inferred crustal cutoff.
 depth=np.r_[z.depth.to_numpy(float),(p.slab+p.slab_unc).to_numpy(float)];depth=depth[np.isfinite(depth)];maxdep=max(75,25*np.ceil(depth.max()/25)) if len(depth) else 100
 draw_events(G,z,p.slab.to_numpy(float),p.slab_unc.to_numpy(float),maxdep);draw_events(H,z,p.slab.to_numpy(float),p.slab_unc.to_numpy(float),60,True)
 # Primary and secondary display catalogues by record availability, not by offset/effect size.
 # All source/regime pairs, including insufficient observations, are kept in CSV.
 order=z.groupby('source').size().reindex(st.SOURCES,fill_value=0).sort_values(ascending=False,kind='stable');rank=list(order.index[order.gt(0)])
 primary=s.source if isinstance(s.source,str) and s.source in rank else (rank[0] if rank else None)
 chosen=[primary]+[q for q in rank if q!=primary][:1] if primary else []
 for ax,letter,src in zip((I,J),('i','j'),chosen):
  base_axis(ax,f'{letter}  {st.NAME[src]} · transverse mass','Mass per 5 km',valid);dist_plot(ax,d,m,src)
 for ax in (I,J)[len(chosen):]:ax.set_axis_off()
 for ax in axes[:6]:ax.tick_params(labelbottom=False)
 for ax in (G,H):ax.tick_params(labelbottom=False)
 for ax in (I,J):
  if ax.axison:ax.set_xlabel('Transverse distance (km) · − westward / + eastward',fontsize=7)
 # Row-aligned legends; a figure-level key is split into physical variables, events, magnitudes and mass.
 l1=[Line2D([],[],color=c,ls=ls,lw=1.3,label=f'{k} km') for k,c,ls in SCALE]+[Patch(fc=TEAL,alpha=.16,label='Spatial IQR'),Line2D([],[],color=CLAY,label='Dilatation'),Line2D([],[],color=PLUM,ls='--',label='Max. engineering shear')]
 l2=[Line2D([],[],color=RC[reg],marker='o',ls='',ms=4,label=j.REGNAME[reg]) for reg in REGS]+[Line2D([],[],color=BLUE,label='Slab2'),Patch(fc='#CED9DC',label='Slab2 uncertainty')]
 l3=[Line2D([],[],marker=MARK[src],ls='',mfc='none' if src in (j.OSC,j.US) else GREY,mec=GREY,ms=4.5,label=st.NAME[src]) for src in st.SOURCES]
 l4=[Line2D([],[],color=GREY,marker='o',ls='',ms=np.sqrt(size),label=label) for size,label in MAG]+[Line2D([],[],marker='o',mfc='none',mec=GREY,ls='',ms=np.sqrt(8),label='M missing')]
 l5=[Line2D([],[],color=TEAL,label='|Normal strain| × area'),Line2D([],[],color=TEAL,ls='--',label='Flank excess × area'),Line2D([],[],color=GREY,ls=':',label='Area reference'),Line2D([],[],color=CLAY,marker='|',ls='',label='Sparse seismic bins'),Patch(fc=PALE,label='No common support')]
 # Physical-variable key sits between tensor and depth rows; other keys below x labels.
 fig.legend(handles=l1,loc='lower center',bbox_to_anchor=(.5,(E.get_position().y0+G.get_position().y1)/2-.005),ncol=6,fontsize=6.15,handlelength=1.45,columnspacing=.85,handletextpad=.4)
 for y,hh,nc in [(.125,l2,6),(.094,l3,5),(.062,l4,5),(.018,l5,3)]:fig.legend(handles=hh,loc='lower center',bbox_to_anchor=(.5,y),ncol=nc,fontsize=6.2,handlelength=1.45,columnspacing=.9,handletextpad=.4)
 fig.text(.11,.972,f'{s.id}   {abs(s.lat):g}°S, {abs(s.lon):g}°W',fontsize=12,weight='bold',color=INK)
 fig.text(.11,.947,f'155 km × 50 km  ·  {int(valid.sum())}/31 geodetic bins  ·  {len(z):,} catalogue records',fontsize=7.6,color=INK)
 j.save(fig,out,f'Fig09_{s.id}_Surface_to_depth',dpi)
 # All five catalogues separately in a supplementary distribution plate. No duplicated seismic records within any plotted source.
 fig,axs=plt.subplots(2,3,figsize=(183/25.4,4.1));fig.subplots_adjust(left=.10,right=.98,top=.91,bottom=.22,wspace=.33,hspace=.46)
 for ax,src in zip(axs.flat,st.SOURCES):
  base_axis(ax,st.NAME[src],valid=valid);dist_plot(ax,d,m,src);ax.set_xlabel('Distance (km)',fontsize=6.5)
 axs.flat[5].set_axis_off();axs[0,0].set_ylabel('Mass per 5 km');axs[1,0].set_ylabel('Mass per 5 km');fig.legend(handles=l5[:4]+l2[:4],loc='lower center',ncol=4,fontsize=6.0,bbox_to_anchor=(.5,.015));j.save(fig,out,f'FigS_{s.id}_Distributions_by_catalogue',dpi)
 return dict(id=s.id,lon=s.lon,lat=s.lat,az=s.az,valid_bins=int(valid.sum()),records=len(z),upper=int(z['class'].eq('upper_plate').sum()),interface=int(z['class'].eq('interface').sum()),intraslab=int(z['class'].eq('intraslab').sum()),unclassified=int(z['class'].eq('unclassified').sum()),estimates=int(m.estimable.sum()))

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,required=True);p.add_argument('--audit',type=Path,required=True);p.add_argument('--sections',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--profiles',nargs='+',default=['all']);p.add_argument('--dpi',type=int,default=600);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
 s=pd.read_csv(a.sections);ids=set(s.id)
 if not s.id.is_unique:raise ValueError('Profile IDs must be unique')
 if ids&{'P01','P11','P12','P13','P18','P19'}:raise ValueError('Use revised registry; excluded profiles present')
 if a.profiles!=['all']:
  if not set(a.profiles)<=ids:raise ValueError(f'Unknown profiles: {set(a.profiles)-ids}')
  s=s[s.id.isin(a.profiles)]
 tmp=None
 if a.input.is_file():
  tmp=tempfile.TemporaryDirectory();root=Path(tmp.name)
  with zipfile.ZipFile(a.input) as z:
   for f in z.infolist():
    if not (root/f.filename).resolve().is_relative_to(root.resolve()):raise ValueError('Unsafe archive path')
   z.extractall(root)
 else:root=a.input
 g,e=prep(root,a.audit);rows=[]
 for r in s.itertuples(index=False):
  rows.append(make_plate(root,g,e,r,a.out,a.dpi));print('PROFILE COMPLETE:',r.id,flush=True)
 audit_path=a.out/'profile_atlas_audit.csv';new=pd.DataFrame(rows)
 if audit_path.exists():
  old=pd.read_csv(audit_path);old=old[~old.id.isin(new.id)];new=pd.concat([old,new],ignore_index=True)
 new.sort_values('id').to_csv(audit_path,index=False)
if __name__=='__main__':main()
