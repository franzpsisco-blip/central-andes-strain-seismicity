"""Fixed diagnostic transects and volcano-centred tensor diagnostics. Observational, not source inversion."""
import argparse, importlib.util, json, tempfile, zipfile
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import LogNorm,LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator
sp=importlib.util.spec_from_file_location('systematic',Path(__file__).with_name('05_systematic_tectonic.py'));st=importlib.util.module_from_spec(sp);sp.loader.exec_module(st)
j=st.j;X,EDGES,NB=st.X,st.EDGES,st.NB
SOURCES=st.SOURCES;CUT={**st.CUT,j.OSC:2021,j.US:2022};COL=st.COL
INK='#303C3C';GREY='#83908A';GEO='#3B7770';VOL='#A66A54';PUR='#756583'
REGS=['upper_plate','interface','intraslab','unclassified'];RC=dict(zip(REGS,[VOL,GEO,PUR,'#546D82']))
# Independent geographic reference points (Smithsonian GVP), not fitted source locations.
VOLC=[('Jayu Khota',-67.432,-19.463,355035),('Ollagüe',-68.18,-21.30,355060),('Uturuncu',-67.18,-22.27,355838),('Láscar',-67.73,-23.37,355100),('Cerro Overo',-67.662,-23.52,355097),('Socompa',-68.246,-24.396,355109),('Lastarria',-68.507,-25.168,355120),('Cordón del Azufre',-68.521,-25.336,355121),('Antofagasta VF',-67.4,-26.12,355180)]
def wq(v,w):
 v=np.asarray(v,float);w=np.asarray(w,float);ok=np.isfinite(v+w)&(w>0);v=v[ok];w=w[ok]
 if not len(v):return [np.nan]*3
 i=np.argsort(v);v=v[i];w=w[i];return v[np.minimum(np.searchsorted(np.cumsum(w)/w.sum(),[.25,.5,.75]),len(v)-1)]
def size(z):return np.where(z.mag.isna(),4,np.select([z.mag.lt(2.5),z.mag.lt(4),z.mag.lt(5)],[3,8,16],default=28))
def map_figure(g,s,orig,co,t,mask,ext,out,dpi,root):
 fig=plt.figure(figsize=(183/25.4,6.1));a=fig.add_axes([.065,.18,.43,.74]);b=fig.add_axes([.60,.25,.37,.64]);mag=np.sqrt(t[10][0]**2+t[10][1]**2+2*t[10][2]**2);mag[~mask]=np.nan
 with j.rio.open(j.file(root,'DEM_FULL_RECTANGLE_UNMASKED_GEOREFERENCED.tif')) as dem:
  elev=dem.read(1,masked=True).astype(float).filled(np.nan);db=dem.bounds;dy,dx=np.gradient(elev);relief=np.where(np.hypot(dx,dy)>1,.89+.045*np.cos(np.arctan2(-dx,dy)-2.4),.94);relief[~np.isfinite(elev)]=np.nan
 a.set_facecolor('#F6F5F0');a.imshow(relief,extent=(db.left,db.right,db.bottom,db.top),origin='upper',cmap='gray',vmin=0,vmax=1,alpha=.75,zorder=-1,rasterized=True)
 im=a.imshow(mag,extent=ext,origin='upper',cmap=j.CM,vmin=0,vmax=150,interpolation='nearest',rasterized=True);j.frame(a,(g.lon.min()-.25,g.lon.max()+.25,g.lat.min()-.25,g.lat.max()+.25));a.set_title('a  Regional and interior transects')
 for _,same in orig.groupby(['lon','lat','az'],sort=False):
  r=next(same.itertuples());label='/'.join(same.id);xx,yy=j.forward(dict(lon=r.lon,lat=r.lat,az=r.az),[-77.5,77.5],[0,0]);a.plot(xx,yy,color='white',lw=1.9,zorder=3);a.plot(xx,yy,color='#536F70',lw=.85,zorder=4);a.annotate(label,(r.lon,r.lat),xytext=(-3,4),textcoords='offset points',ha='right',fontsize=5.6,bbox=dict(fc='white',ec='none',pad=.25),zorder=6)
 for r in s.itertuples():
  xx,yy=j.forward(dict(lon=r.lon,lat=r.lat,az=r.az),[-77.5,77.5],[0,0]);a.plot(xx,yy,color='white',lw=1.9,zorder=3);a.plot(xx,yy,color='#536F70' if r.id=='P06B' else VOL,lw=1.15,ls='-' if r.bilateral else '--',zorder=4);a.annotate(r.id,(xx[1],yy[1]),xytext=(3,0),textcoords='offset points',fontsize=6.2,bbox=dict(fc='white',ec='none',pad=.2),zorder=6)
 for _,lon,lat,_ in VOLC:a.scatter(lon,lat,marker='^',s=15,color='#BC9759',edgecolor=INK,lw=.4,zorder=5)
 colspec=SOURCES;mat=np.array([[co.loc[(co.id==id0)&(co.source==src),'records'].sum() for src in colspec] for id0 in s.id]);mx=max(10,mat.max());im2=b.imshow(np.ma.masked_where(mat==0,mat),aspect='auto',cmap=LinearSegmentedColormap.from_list('counts',['#E5DDCB','#B4C3AD','#5F8D83','#4A415F']),norm=LogNorm(1,mx));b.set_facecolor('#F1F1EE');b.set_title('b  Recorded events by catalogue');b.set_yticks(range(len(s)),[f'{r.id} · {abs(r.lat):g}°S' for r in s.itertuples()],fontsize=6.2);b.set_xticks(range(len(colspec)),['Peru','Chile','Atacama','OSC','USGS'],fontsize=5.9);b.tick_params(length=0)
 for i in range(len(s)):
  for k in range(len(colspec)):n=int(mat[i,k]);b.text(k,i,f'{n:,}' if n else '–',ha='center',va='center',fontsize=6,color='white' if n>mx*.12 else INK)
 ca=fig.add_axes([.10,.125,.34,.013]);fig.colorbar(im,cax=ca,orientation='horizontal',ticks=[0,50,100,150],extend='max',label='Tensor norm (nstrain/yr)');cb=fig.add_axes([.64,.16,.29,.013]);fig.colorbar(im2,cax=cb,orientation='horizontal',ticks=[k for k in [1,10,100,1000] if k<=mx],label='Recorded events');fig.legend(handles=[Line2D([],[],color='#536F70',label='Slab2-oriented (incl. P06B)'),Line2D([],[],color=VOL,label='67.5°W E–W'),Line2D([],[],color=VOL,ls='--',label='Partial support'),Line2D([],[],marker='^',mfc='#BC9759',mec=INK,ls='',label='Volcanic reference centre')],loc='lower center',bbox_to_anchor=(.5,.012),ncol=2,fontsize=6.1);j.save(fig,out,'Fig08_Regional_interior_transects',dpi)

def volcano(g,e,out,dpi):
 vv=pd.DataFrame(VOLC,columns=['name','lon','lat','gvp_id']);vv['url']=vv.gvp_id.map(lambda k:f'https://volcano.si.edu/volcano.cfm?vn={k}');vv.to_csv(out/'volcanic_reference_centres.csv',index=False);rings=[0,15,30,50,75];rows=[];evrows=[]
 for r in vv.itertuples():
  a=g[g.lat.between(r.lat-.9,r.lat+.9)&g.lon.between(r.lon-1,r.lon+1)].copy();az,_,d=j.GEO.inv(np.full(len(a),r.lon),np.full(len(a),r.lat),a.lon,a.lat);a['r']=d/1000;sn=np.sin(np.deg2rad(az));cs=np.cos(np.deg2rad(az))
  for k in (5,10,20):a[f'rr{k}']=sn*sn*a[f'exx{k}']+cs*cs*a[f'eyy{k}']+2*sn*cs*a[f'exy{k}'];a[f'tt{k}']=a[f'exx{k}']+a[f'eyy{k}']-a[f'rr{k}']
  b=e[e.latitude.between(r.lat-.9,r.lat+.9)&e.longitude.between(r.lon-1,r.lon+1)].copy();_,_,dd=j.GEO.inv(np.full(len(b),r.lon),np.full(len(b),r.lat),b.longitude,b.latitude);b['r']=dd/1000;b=b[b.depth.ge(0)&b['class'].isin(REGS)]
  for lo,hi in zip(rings[:-1],rings[1:]):
   q=a[a.r.ge(lo)&a.r.lt(hi)];coverage=q.area.sum()*.02**2*111.132*111.320/(np.pi*(hi*hi-lo*lo));z=b[b.r.ge(lo)&b.r.lt(hi)]
   for k in (5,10,20):
    for metric in ('norm','dilat','rr','tt'):
     vals=wq(q[f'{metric}{k}'],q.area) if len(q)>=20 else [np.nan]*3;rows.append(dict(name=r.name,r_lo=lo,r_hi=hi,scale=k,metric=metric,pixels=len(q),approx_coverage=coverage,q25=vals[0],median=vals[1],q75=vals[2]))
   for src in SOURCES:
    for reg in REGS:
     zz=z[z.source.eq(src)&z['class'].eq(reg)];evrows.append(dict(name=r.name,source=src,regime=reg,r_lo=lo,r_hi=hi,records=len(zz),unique_pixels=zz.pixel.nunique(),shallow_0_15=int(zz.depth.lt(15).sum()),shallow_0_30=int(zz.depth.lt(30).sum()),depth_median=zz.depth.median(),approx_coverage=coverage))
 d=pd.DataFrame(rows);se=pd.DataFrame(evrows);d.to_csv(out/'volcanic_annular_tensor.csv',index=False);se.to_csv(out/'volcanic_annular_seismicity.csv',index=False)
 fig,axs=plt.subplots(3,3,figsize=(183/25.4,6.4),sharex=True);fig.subplots_adjust(left=.10,right=.98,top=.94,bottom=.16,wspace=.35,hspace=.45)
 for a,r in zip(axs.flat,vv.itertuples()):
  sub=d[(d.name==r.name)&d.scale.eq(10)];a.set_title(r.name,fontsize=7.2);a.axhline(0,color=GREY,lw=.5);a.grid(axis='y',alpha=.2)
  for metric,c,ls in [('rr',GEO,'-'),('tt',PUR,'--'),('dilat',VOL,':')]:
   q=sub[sub.metric.eq(metric)].sort_values('r_lo');xx=(q.r_lo+q.r_hi)/2;a.plot(xx,q['median'],marker='o',ms=2.7,lw=1.05,color=c,ls=ls);a.fill_between(xx,q.q25,q.q75,color=c,alpha=.09,lw=0)
  for q in sub[sub.metric.eq('rr')].itertuples():
   if q.approx_coverage<.6:a.axvspan(q.r_lo,q.r_hi,color='#DDE0DB',alpha=.6,lw=0,zorder=0)
  a.set_xlim(0,75);a.set_xticks([0,25,50,75]);a.yaxis.set_major_locator(MaxNLocator(4))
 for a in axs[:,0]:a.set_ylabel('Strain (nstrain/yr)')
 fig.supxlabel('Radial distance from reference centre (km)',y=.08,fontsize=7);fig.legend(handles=[Line2D([],[],color=c,ls=ls,label=l) for c,ls,l in [(GEO,'-','Radial'),(PUR,'--','Tangential'),(VOL,':','Dilatation')]]+[plt.Rectangle((0,0),1,1,fc='#DDE0DB',label='Coverage <60%')],loc='lower center',bbox_to_anchor=(.5,.012),ncol=4,fontsize=6.2);j.save(fig,out,'Fig10_Volcanic_radial_tensor',dpi)
 ss=se[se.r_hi.le(30)].groupby(['name','source'])[['records','shallow_0_15','shallow_0_30']].sum().reset_index();ss.to_csv(out/'volcanic_30km_support.csv',index=False)
 fig,axs=plt.subplots(1,2,figsize=(183/25.4,4.6));fig.subplots_adjust(left=.25,right=.98,top=.89,bottom=.16,wspace=.25)
 for a,field,title in zip(axs,['shallow_0_30','records'],['a  Depth 0–30 km','b  All accepted depths']):
  mat=ss.pivot(index='name',columns='source',values=field).reindex(index=vv.name,columns=SOURCES).fillna(0).to_numpy();mx=max(10,mat.max());im=a.imshow(np.ma.masked_where(mat==0,mat),aspect='auto',cmap=LinearSegmentedColormap.from_list('record',['#E3D7C0','#A4BAAB','#4D7D75','#554763']),norm=LogNorm(1,mx));a.set_facecolor('#F1F1EE');a.set_title(title,fontsize=7.2);a.set_xticks(range(5),['PE','CH','AT','OSC','US']);a.set_yticks(range(len(vv)),vv.name if a is axs[0] else ['']*len(vv),fontsize=6.4);a.tick_params(length=0)
  for i in range(mat.shape[0]):
   for k in range(mat.shape[1]):a.text(k,i,f'{int(mat[i,k]):,}' if mat[i,k]>0 else '–',ha='center',va='center',fontsize=5.8,color='white' if mat[i,k]>mx*.12 else INK)
  fig.colorbar(im,ax=a,orientation='horizontal',fraction=.055,pad=.12,ticks=[k for k in [1,10,100,1000] if k<=mx],label='Recorded events')
 j.save(fig,out,'FigS_Volcanic_seismic_support',dpi);return d

def interior_quantitative(g,e,s,me,out,dpi):
 main=me.query("angle==0 and half_km==25 and scale==10 and rule=='absolute' and policy=='all' and weight=='record'");rows=[]
 windows={j.PE:(2022,2024),j.CH:(2018,2021),j.AT:(2020,2024),j.OSC:(2018,2022),j.US:(2018,2025)}
 for r in s.itertuples():
  a,b=st.local(g,e,r.lon,r.lat,r.az);c,v=st.support(a,25);ref=st.hist(c.x,c.area);ref[~v]=0;nn=c.groupby('bin').nn10.median().reindex(range(NB)).to_numpy();nn[~v]=np.nan;pg=np.abs(nn)*ref;z=b[b.y.abs().le(25)&b.depth.ge(0)&b['class'].isin(REGS)];z=z[v[z.bin]]
  for q in main[(main.id==r.id)&main.period.eq('late')].itertuples():
   if not np.isfinite(q.offset):continue
   sub=z[z.source.eq(q.source)&z['class'].eq(q.regime)&z.time.dt.year.ge(CUT[q.source])];yr0=CUT[q.source];yr1=windows[q.source][1];end=yr1*4+(0 if q.source==j.AT else 3);tq=sub.time.dt.year*4+(sub.time.dt.month-1)//3;hh=np.array([st.hist(sub.loc[tq.eq(i),'x']) for i in range(yr0*4,end+1)]);hh[:,~v]=0;nq=int((hh.sum(1)>0).sum());lo=hi=gl=gh=np.nan
   if nq>=6 and len(sub)>=30:
    rng=np.random.default_rng(20261213);d=hh[rng.integers(len(hh),size=(399,len(hh)))].sum(1);vv=[]
    for h in d:
     if h.sum()>=10 and np.count_nonzero(h)>=3:
      m=st.metrics(pg,h,ref);vv.append([m['offset'],m['gain_km']])
    if len(vv)>=100:ll,uu=np.quantile(vv,[.025,.975],axis=0);lo,gl=ll;hi,gh=uu
   sens=me[(me.id==q.id)&me.source.eq(q.source)&me.regime.eq(q.regime)&me.period.eq('late')].dropna(subset=['offset']);early=main[(main.id==q.id)&main.source.eq(q.source)&main.regime.eq(q.regime)&main.period.eq('early')];rows.append(dict(id=q.id,lat=r.lat,source=q.source,regime=q.regime,late_records=q.records,late_offset=q.offset,late_gain=q.gain_km,late_overlap=q.overlap,early_offset=early.iloc[0].offset if len(early) else np.nan,sensitivity_n=len(sens),sign_agreement=float((np.sign(sens.offset)==np.sign(q.offset)).mean()),offset_min=sens.offset.min(),offset_max=sens.offset.max(),gain_min=sens.gain_km.min(),gain_max=sens.gain_km.max(),quarter_low=lo,quarter_high=hi,gain_low=gl,gain_high=gh,occupied_quarters=nq))
 d=pd.DataFrame(rows);d.to_csv(out/'interior_robust_summary.csv',index=False)
 fig,axs=plt.subplots(1,2,figsize=(183/25.4,max(4.6,.28*len(d)+1.4)),sharey=True,gridspec_kw={'width_ratios':[1.2,1]});fig.subplots_adjust(left=.29,right=.98,top=.92,bottom=.17,wspace=.24);aa,bb=axs
 for i,r in enumerate(d.itertuples()):
  c=RC[r.regime];aa.hlines(i,r.offset_min,r.offset_max,color=c,lw=3,alpha=.30);bb.hlines(i,r.gain_min,r.gain_max,color=c,lw=3,alpha=.30);aa.scatter(r.late_offset,i+.10,marker='s',s=21,color=c,zorder=4);bb.scatter(r.late_gain,i,marker='s',s=21,color=c,zorder=4)
  if np.isfinite(r.early_offset):aa.scatter(r.early_offset,i-.10,facecolor='white',edgecolor=c,lw=.9,s=20,zorder=4)
  if np.isfinite(r.quarter_low+r.quarter_high):aa.hlines(i+.10,r.quarter_low,r.quarter_high,color=c,lw=.8,zorder=3)
  if np.isfinite(r.gain_low+r.gain_high):bb.hlines(i,r.gain_low,r.gain_high,color=c,lw=.8,zorder=3)
 aa.set_yticks(range(len(d)),[f'{r.id} · {st.NAME[r.source]} · {"slab" if r.regime=="intraslab" else r.regime.replace("unclassified","unclass.")}' for r in d.itertuples()],fontsize=6.0);aa.set_ylim(len(d)-.5,-.5);bb.tick_params(labelleft=False,left=False);aa.set_title('a  Transverse median separation');bb.set_title('b  Gain relative to area');aa.set_xlabel('Signed distance (km)');bb.set_xlabel('W₁ gain (km)')
 for ax in axs:ax.axvline(0,color=GREY,lw=.6,ls='--');ax.grid(axis='x',alpha=.2);ax.xaxis.set_major_locator(MaxNLocator(5))
 fig.legend(handles=[Line2D([],[],marker='o',mfc='white',mec=INK,ls='',label='Early',ms=4),Line2D([],[],marker='s',color=INK,ls='',label='Later',ms=4),Line2D([],[],color=GREY,lw=3,alpha=.35,label='Sensitivity range'),Line2D([],[],color=GREY,lw=.8,label='Quarter interval (95%)'),Line2D([],[],color=RC['intraslab'],lw=2,label='Intraslab'),Line2D([],[],color=RC['unclassified'],lw=2,label='Unclassified')],loc='lower center',bbox_to_anchor=(.5,.006),ncol=3,fontsize=6.1);j.save(fig,out,'FigS_Interior_separation_robustness',dpi)
 return d

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,required=True);p.add_argument('--audit',type=Path,required=True);p.add_argument('--regional',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--dpi',type=int,default=600);a=p.parse_args();out=a.out;out.mkdir(parents=True,exist_ok=True);tmp=None
 if a.input.is_file():
  tmp=tempfile.TemporaryDirectory();root=Path(tmp.name)
  with zipfile.ZipFile(a.input) as z:
   for f in z.infolist():
    if not (root/f.filename).resolve().is_relative_to(root.resolve()):raise ValueError('Unsafe archive path')
   z.extractall(root)
 else:root=a.input
 tr,shape,mask,ve,vn,t,ext=j.grid(root);g=pd.read_csv(a.audit/'native_geodetic.csv.gz').sort_values('pixel').reset_index(drop=True);assert np.array_equal(g.pixel,np.flatnonzero(mask));e=pd.read_csv(a.audit/'native_events.csv.gz',low_memory=False);e.time=pd.to_datetime(e.time,format='mixed',utc=True);e['day']=e.time.dt.floor('D');e['mag']=pd.to_numeric(e.magnitude_reported,errors='coerce');e['mt']=e.magnitude_type_reported.fillna('UNKNOWN').str.upper();assert e.pixel.isin(g.pixel).all();e=e.merge(g[['pixel','lon','lat']].rename(columns={'lon':'pixel_lon','lat':'pixel_lat'}),on='pixel',validate='many_to_one')
 for k in (5,10,20):
  for n,v in zip(('exx','eyy','exy'),t[k][:,mask]):g[f'{n}{k}']=v
 orig=pd.read_csv(a.regional/'systematic_sections.csv');sections=[];screen=[];profiles=[];counts=[];metrics=[]
 near=g[g.lat.between(-21.8,-21.2)&g.lon.between(-69.3,-68.7)]
 strike=j.sample(j.file(root,'sam_slab2_str*.grd'),near.lon,near.lat,True);strike=strike[np.isfinite(strike)]
 u=np.mean(np.exp(2j*np.deg2rad(strike))) if len(strike)>=10 else complex(np.nan,np.nan)
 if not np.isfinite(u) or abs(u)<.75:raise RuntimeError('P06B: unstable Slab2 strike')
 az0=float(np.rad2deg(np.angle(u))/2)
 # Fixed author-requested set. P06B is a diagnostic, not an eligible early-screen corridor.
 targets=[('P06B',-69.,-21.5,az0,'Intermediate western diagnostic; local Slab2 strike'),('P14',-67.5,-21.75,0.,'Fixed meridian; author-requested south shift'),('P15',-67.5,-22.5,0.,'Fixed meridian'),('P16',-67.5,-23.5,0.,'Fixed meridian'),('P17',-67.5,-24.5,0.,'Fixed meridian')]
 for lat0 in (-21.5,-21.75,-22.):
  cc,bb=st.local(g,e,-67.5,lat0,0);_,vv=st.support(cc,25);screen.append(dict(id='P14_position_check',lat=lat0,lon=-67.5,bins=int(vv.sum()),bilateral=bool(vv.sum()>=24 and min(vv[X<=-50].sum(),vv[X>=50].sum())>=3),selected=lat0==-21.75))
 for id0,lon,lat,az,selection in targets:
  c,b=st.local(g,e,lon,lat,az);q,v=st.support(c,25);bilateral=bool(v.sum()>=24 and min(v[X<=-50].sum(),v[X>=50].sum())>=3);screen.append(dict(id=id0,lat=lat,lon=lon,bins=int(v.sum()),bilateral=bilateral,selected=True))
  sections.append(dict(id=id0,lon=lon,lat=lat,az=az,valid_bins=int(v.sum()),bilateral=bilateral,selection=selection));z=b[b.y.abs().le(25)&b.depth.ge(0)&b['class'].isin(REGS)].copy();z=z[v[z.bin]];pp=pd.DataFrame({'id':id0,'x':X,'valid':v})
  for k in (5,10,20):
   group=q.groupby('bin')[f'nn{k}'];pp[f'nn{k}']=group.median().reindex(range(NB)).where(v).to_numpy()
   if k==10:
    for name,quant in [('q25',.25),('q75',.75)]:pp[f'nn10_{name}']=group.quantile(quant).reindex(range(NB)).where(v).to_numpy()
  xx,yy=j.forward(dict(lon=lon,lat=lat,az=az),X,np.zeros(NB));pp['slab']=-j.sample(j.file(root,'sam_slab2_dep*.grd'),xx,yy,True);pp['slab_unc']=j.sample(j.file(root,'sam_slab2_unc*.grd'),xx,yy,True);profiles.append(pp)
  for src in SOURCES:
   for reg in REGS:
    zz=z[z.source.eq(src)&z['class'].eq(reg)];counts.append(dict(id=id0,source=src,regime=reg,records=len(zz),pixels=zz.pixel.nunique(),shallow_0_30=int(zz.depth.lt(30).sum()),depth_median=zz.depth.median()))
  for angle in (-15,0,15):
   ac,bc=(c,b) if angle==0 else st.local(g,e,lon,lat,az+angle)
   for half in (15,25,50):
    aa,valid=st.support(ac,half);geo_ok=valid.sum()>=24 and min(valid[X<=-50].sum(),valid[X>=50].sum())>=3;ref=st.hist(aa.x,aa.area);ref[~valid]=0;bb=bc[bc.y.abs().le(half)&bc.depth.ge(0)&bc['class'].isin(REGS)];bb=bb[valid[bb.bin]];pgs={}
    for k in (5,10,20):
     nn=aa.groupby('bin')[f'nn{k}'].median().reindex(range(NB)).to_numpy();nn[~valid]=np.nan
     for rule in ('absolute','equal_flanks','higher_flank'):pgs[k,rule]=st.mass(nn,rule)*ref
    for (src,reg),group in bb.groupby(['source','class']):
     if len(group)<10:continue
     for period in ('early','late'):
      sub=group[group.time.dt.year.lt(CUT[src]) if period=='early' else group.time.dt.year.ge(CUT[src])];pols={'all':sub,'ML_ge_2.5':sub[sub.mt.eq('ML')&sub.mag.ge(2.5)]}
      if src==j.AT:pols['strict_location']=sub[sub.qc_atacama.eq(True)]
      if reg=='intraslab':pols['slab_consistent']=sub[np.isfinite(sub.slab+sub.slab_unc)&(sub.depth>=sub.slab-np.maximum(15,sub.slab_unc))]
      for pol,q0 in pols.items():
       for weight in ('record','pixel','pixel_day'):
        if weight=='record':q1=q0;h=st.hist(q1.x)
        else:q1=q0[q0.x_grid.abs().lt(77.5)&q0.y_grid.abs().le(half)].drop_duplicates(['pixel']+(['day'] if weight=='pixel_day' else []));q1=q1[valid[st.binid(q1.x_grid)]];h=st.hist(q1.x_grid)
        h[~valid]=0;ok=geo_ok and h.sum()>=10 and np.count_nonzero(h)>=3 and q1.pixel.nunique()>=5
        for (k,rule),pg in pgs.items():
         m=st.metrics(pg,h if ok else np.zeros(NB),ref);metrics.append(dict(id=id0,source=src,regime=reg,angle=angle,half_km=half,scale=k,rule=rule,period=period,policy=pol,weight=weight,records=len(q0),weighted_count=int(h.sum()),pixels=q1.pixel.nunique(),valid_bins=int(valid.sum()),bilateral=bool(geo_ok),**m))
  print(id0,lat,'bins',int(v.sum()),'records',len(z),flush=True)
 s=pd.DataFrame(sections);pr=pd.concat(profiles,ignore_index=True);co=pd.DataFrame(counts);me=pd.DataFrame(metrics);pd.DataFrame(screen).to_csv(out/'interior_candidate_screen.csv',index=False);s.to_csv(out/'interior_sections.csv',index=False);pd.concat([orig.assign(domain='Existing Slab2-oriented'),s.assign(domain=np.where(s.id.eq('P06B'),'Intermediate Slab2 diagnostic','Fixed interior E-W'))],ignore_index=True).sort_values('id').to_csv(out/'all_P_sections.csv',index=False);pr.to_csv(out/'interior_profiles.csv',index=False);co.to_csv(out/'interior_catalogue_support.csv',index=False);me.to_csv(out/'interior_distribution_metrics.csv',index=False)
 me.query("angle==0 and half_km==25 and scale==10 and rule=='absolute' and policy=='all' and weight=='record'").to_csv(out/'interior_main_metrics.csv',index=False);map_figure(g,s,orig,co,t,mask,ext,out,a.dpi,root);vd=volcano(g,e,out,a.dpi);interior_quantitative(g,e,s,me,out,a.dpi)
 val=me.dropna(subset=['offset','gain_km']);checks={'unique_P_ids':not pd.concat([orig.id,s.id]).duplicated().any(),'fixed_interior_longitude':bool(s.loc[s.id.ne('P06B'),'lon'].eq(-67.5).all()),'requested_set':set(s.id)=={'P06B','P14','P15','P16','P17'},'excluded_ids_absent':not set(pd.concat([orig.id,s.id]))&{'P01','P11','P12','P13','P18','P19'},'bilateral_metrics':bool(val.bilateral.all()),'gain_arithmetic':bool(np.allclose(val.gain_km,val.area_w1_km-val.w1_km)),'overlap_bounds':bool(val.overlap.between(-1e-9,1+1e-9).all()),'minimum_records':bool(val.weighted_count.ge(10).all()),'unclassified_preserved':bool(me.loc[me.source.isin([j.OSC,j.US]),'regime'].eq('unclassified').all()),'radial_coverage_nonnegative':bool(vd.approx_coverage.ge(0).all())};assert all(checks.values()),checks;pd.DataFrame(list(checks.items()),columns=['check','passed']).to_csv(out/'interior_release_checks.csv',index=False);(out/'interior_summary.json').write_text(json.dumps({'old_P':len(orig),'additional_P':len(s),'fixed_interior_P':int(s.id.ne('P06B').sum()),'bilateral_interior_P':int(s.bilateral.sum()),'interior_metric_rows':len(me),'evaluable_metric_rows':len(val),'checks':checks,'limits':'Fixed interior E-W and intermediate Slab2 diagnostic distinct from original early-support sample; selected volcano references not exhaustive; no source inversion, detectability model, or volcanic-event classification.'},indent=2));print('INTERIOR COMPLETE',out,flush=True)
if __name__=='__main__':main()
