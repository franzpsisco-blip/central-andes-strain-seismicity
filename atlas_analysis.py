"""Reproducible companion figures from archived grids and catalogue records."""
from pathlib import Path
import numpy as np,pandas as pd,rasterio,matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm, LogNorm, LinearSegmentedColormap
from scipy.ndimage import gaussian_filter
from pyproj import Geod
D=Path('data'); F=Path('figures'); R=Path('results')
F.mkdir(exist_ok=True);R.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'figure.facecolor':'white'})
DIV=LinearSegmentedColormap.from_list('matte',['#557D96','#F5F2EA','#AA6958']); SEQ=LinearSegmentedColormap.from_list('teal',['#F6F4ED','#A4B8AF','#427A78','#29454F'])
COLORS={'upper_plate':'#A96F59','interface':'#718C83','intraslab':'#537B99','unclassified':'#9A91A8'}
SOURCES={'PERU_GJI_2026':'Peru · GJI','CHILE_ESSD_2026':'Chile · ESSD','ATACAMA_TEMP':'Atacama T','ATACAMA_PERM':'Atacama P','OSC':'Bolivia · OSC','USGS_2018_2025':'USGS'}
GEO=Geod(ellps='WGS84')

def save(fig,name):
 p=F/(name+'.png');fig.savefig(p,dpi=220,bbox_inches='tight',pad_inches=.08);fig.savefig(F/(name+'.pdf'),bbox_inches='tight',pad_inches=.08);plt.close(fig);return p

def load_grid(name):
 with rasterio.open(D/'grids'/name) as s: return s.read(1,masked=True).astype(float).filled(np.nan),s.transform,s.bounds

def data_grid():
 g=pd.read_csv(D/'native_geodetic.csv.gz');ve,tr,b=load_grid('VE_V15_ENU_mm_per_year.tif');vn,_,_=load_grid('VN_V15_ENU_mm_per_year.tif');idx=g.pixel.to_numpy(int);assert len(g)==107320 and g.pixel.is_unique
 mask=np.zeros(ve.size,bool);mask[idx]=True;mask=mask.reshape(ve.shape)
 def masked(a):return np.where(mask,a,np.nan)
 t={k:tuple(masked(load_grid(f'V15_STRAIN_{c}_{k}KM_nstrain_per_year.tif')[0]) for c in ['EXX','EYY','EXY']) for k in [5,10,20]}
 return g,ve,vn,tr,b,mask,t

def mapfmt(ax):
 ax.set(xlim=(-73.6,-64.7),ylim=(-26.95,-14.4),aspect=1/np.cos(np.radians(21)),xticks=[-72,-69,-66],yticks=[-26,-24,-22,-20,-18,-16]);ax.set_xticklabels(['72°W','69°W','66°W']);ax.set_yticklabels(['26°S','24°S','22°S','20°S','18°S','16°S'])

def panel(ax,a,b,label,letter,sign=True,lim=None,unit='nstrain yr⁻¹'):
 if lim is None:lim=np.nanpercentile(np.abs(a),98)
 im=ax.imshow(a,extent=(b.left,b.right,b.bottom,b.top),cmap=DIV if sign else SEQ,vmin=-lim if sign else 0,vmax=lim,origin='upper',interpolation='nearest');mapfmt(ax);ax.set_title(label,fontsize=10);ax.text(.035,.97,letter,transform=ax.transAxes,va='top',fontweight='bold',bbox=dict(facecolor='white',edgecolor='none',alpha=.8,pad=2));ax.figure.colorbar(im,ax=ax,location='bottom',shrink=.85,pad=.055,label=unit,extend='both' if sign else 'max')

def vorticity(ve,vn,tr,mask):
 # Gaussian local affine gradients: exactly the moment convention used in the recovered perturbation script.
 w=np.isfinite(ve+vn).astype(float); E=np.nan_to_num(ve);N=np.nan_to_num(vn);dy=abs(tr.e)*111.132;dx=abs(tr.a)*111.320*np.cos(np.deg2rad(-21));s=(10/dy,10/dx);sy,sx=s
 def f(a,o=(0,0)):return gaussian_filter(a,sigma=s,order=o,mode='constant',cval=0,truncate=4)
 W=f(w);X=sx*sx*f(w,(0,1));Y=sy*sy*f(w,(1,0));XX=sx**4*f(w,(0,2))+sx*sx*W;YY=sy**4*f(w,(2,0))+sy*sy*W;XY=sx*sx*sy*sy*f(w,(1,1));mx=X/np.maximum(W,1e-12);my=Y/np.maximum(W,1e-12);A=XX-X*mx;B=XY-X*my;C=YY-Y*my;det=A*C-B*B
 def grad(v):
  V=f(v*w);vx=sx*sx*f(v*w,(0,1))-mx*V;vy=sy*sy*f(v*w,(1,0))-my*V
  with np.errstate(divide='ignore',invalid='ignore'):return np.where(mask,(C*vx-B*vy)/det/dx*1000,np.nan),np.where(mask,-(A*vy-B*vx)/det/dy*1000,np.nan)
 exx,exy=grad(E);eyx,eyy=grad(N);return eyx-exy,(exx,eyy,(exy+eyx)/2)

def tensor_atlas():
 g,ve,vn,tr,b,mask,t=data_grid();idx=g.pixel.to_numpy(int);paths=[];rows=[]
 derived={}
 for k,(xx,yy,xy) in t.items():
  trace=xx+yy;rad=np.hypot((xx-yy)/2,xy);lmax=trace/2+rad;lmin=trace/2-rad;norm=np.sqrt(xx**2+yy**2+2*xy**2);reg=np.where(lmin>=0,2,np.where(lmax<=0,0,1)).astype(float);reg[~mask]=np.nan
  for a,col in [(trace,'dilat'),(2*rad,'shear'),(norm,'norm'),(np.maximum(lmax,0),'ext'),(np.maximum(-lmin,0),'short')]:np.testing.assert_allclose(a.ravel()[idx],g[f'{col}{k}'],atol=1e-5)
  derived[k]=(trace,rad,lmax,lmin,norm,reg)
  for label,a in [('dilatation',trace),('max_tensorial_shear',rad),('principal_max',lmax),('principal_min',lmin),('norm',norm)]:
   v=a[mask];rows.append(dict(scale_km=k,component=label,n=len(v),p05=np.percentile(v,5),median=np.median(v),p95=np.percentile(v,95)))
  for i,name in enumerate(['biaxial shortening','mixed','biaxial extension']):rows.append(dict(scale_km=k,component=name,n=int((reg==i).sum()),fraction=float((reg[mask]==i).mean())))
 fig,axs=plt.subplots(2,3,figsize=(10,10),layout='constrained');xx,yy,xy=t[10];trace,rad,lmax,lmin,norm,reg=derived[10]
 for ax,v,l,letter in zip(axs.flat,[xx,yy,xy,trace,lmax,lmin],['East normal','North normal','Tensorial shear','Areal dilatation','Maximum principal','Minimum principal'],'abcdef'):panel(ax,v,b,l,letter)
 paths.append(save(fig,'12_tensor_decomposition_10km'))
 fig,axs=plt.subplots(3,3,figsize=(10,14),layout='constrained');lims=[np.nanpercentile(np.abs(derived[5][i]),98) for i in [4,0,1]]
 for i,k in enumerate([5,10,20]):
  for j,(v,label,sign) in enumerate([(derived[k][4],'Strain magnitude',False),(derived[k][0],'Dilatation',True),(derived[k][1],'Maximum tensorial shear',False)]):panel(axs[i,j],v,b,f'{label} · {k} km','abcdefghi'[i*3+j],sign,lims[j])
 paths.append(save(fig,'13_multiscale_tensor_invariants'))
 fig,axs=plt.subplots(1,3,figsize=(10,5.6),layout='constrained');cmap=ListedColormap(['#69899C','#E0D4B9','#B77763']);normc=BoundaryNorm([-.5,.5,1.5,2.5],3)
 for ax,k,letter in zip(axs,[5,10,20],'abc'):
  im=ax.imshow(derived[k][5],extent=(b.left,b.right,b.bottom,b.top),origin='upper',cmap=cmap,norm=normc);mapfmt(ax);ax.set_title(f'{letter}   {k} km')
 cb=fig.colorbar(im,ax=axs,location='bottom',shrink=.75,ticks=[0,1,2]);cb.ax.set_xticklabels(['Shortening','Mixed','Extension']);paths.append(save(fig,'14_principal_strain_regimes'))
 vort,grad=vorticity(ve,vn,tr,mask); diag=[]
 for label,a,q in zip(['EXX','EYY','EXY'],grad,t[10]):
  err=(a-q)[mask];diag.append(dict(component=label,rmse=float(np.sqrt(np.mean(err**2))),pearson=float(np.corrcoef(a[mask],q[mask])[0,1])))
 pd.DataFrame(diag).to_csv(R/'auxiliary_gradient_check.csv',index=False)
 fig,ax=plt.subplots(figsize=(4.2,6.2),layout='constrained');panel(ax,vort,b,'Vertical vorticity · auxiliary 10 km','a',unit='nrad yr⁻¹');paths.append(save(fig,'15_vorticity_auxiliary_10km'))
 table=pd.DataFrame(rows);table.to_csv(R/'tensor_invariants_by_scale.csv',index=False);return table,paths

def seismic_atlas():
 e=pd.read_csv(D/'catalogue_context.csv.gz'); e=e[e.longitude.between(-73.6,-64.7,inclusive='left')&e.latitude.between(-26.95,-14.4,inclusive='left')].copy();e['ix']=np.floor((e.longitude+73.6)/.1).astype(int);e['iy']=np.floor((e.latitude+26.95)/.1).astype(int);sets={s:set(zip(q.ix,q.iy)) for s,q in e.groupby('source')};allcells=set.union(*sets.values());counts=[];paths=[]
 for s in SOURCES:
  q=e[e.source.eq(s)];counts.append(dict(source=s,records=len(q),occupied_cells=len(sets[s]),occupied_fraction=len(sets[s])/len(allcells),first_year=q.year.min(),last_year=q.year.max()))
 c=pd.DataFrame(counts);c.to_csv(R/'catalogue_coverage.csv',index=False);overlap=pd.DataFrame([[len(sets[s]&sets[t])/min(len(sets[s]),len(sets[t])) for t in SOURCES] for s in SOURCES],index=SOURCES.keys(),columns=SOURCES.keys());overlap.to_csv(R/'catalogue_overlap_coefficient.csv')
 fig,axs=plt.subplots(2,3,figsize=(10,10),layout='constrained');nx=89;ny=126
 for ax,(s,label),letter in zip(axs.flat,SOURCES.items(),'abcdef'):
  q=e[e.source.eq(s)];h,_,_=np.histogram2d(q.latitude,q.longitude,bins=[ny,nx],range=[[-26.95,-14.35],[-73.6,-64.7]]);im=ax.imshow(np.ma.masked_equal(h,0),origin='lower',extent=(-73.6,-64.7,-26.95,-14.35),cmap=SEQ,norm=LogNorm(vmin=1,vmax=max(2,h.max())));mapfmt(ax);ax.set_title(f'{letter}   {label} · {len(q):,}');fig.colorbar(im,ax=ax,location='bottom',shrink=.8,label='Records per 0.1° cell')
 paths.append(save(fig,'16_seismic_catalogue_coverage'))
 fig,axs=plt.subplots(1,2,figsize=(10,4.4),layout='constrained');ax=axs[0];im=ax.imshow(overlap,cmap=SEQ,vmin=0,vmax=1);labels=list(SOURCES.values());ax.set_xticks(range(6),labels,rotation=45,ha='right');ax.set_yticks(range(6),labels)
 for i in range(6):
  for j in range(6):ax.text(j,i,f'{overlap.iloc[i,j]:.2f}',ha='center',va='center',color='white' if overlap.iloc[i,j]>.65 else '#252525',fontsize=8)
 ax=axs[1];ax.barh(labels,c.occupied_fraction*100,color='#628B87');ax.invert_yaxis();ax.set(xlabel='Occupied cells (% of union)');paths.append(save(fig,'17_catalogue_overlap'))
 native=pd.read_csv(D/'native_events.csv.gz');native=native[native['class'].isin(COLORS)&native.depth.ge(0)].copy();fig,axs=plt.subplots(1,4,figsize=(12,5),layout='constrained')
 for ax,(reg,color),letter in zip(axs,COLORS.items(),'abcd'):
  q=native[native['class'].eq(reg)];ax.scatter(q.longitude,q.latitude,s=1.2 if len(q)>10000 else 5,c=color,alpha=.35 if len(q)>10000 else .75,linewidths=0,rasterized=True);mapfmt(ax);ax.set_title(f'{letter}  {reg.replace("_"," ").title()}\n{len(q):,} records')
 paths.append(save(fig,'18_seismicity_tectonic_classes'));native.groupby(['source','class']).size().rename('records').to_csv(R/'seismicity_class_counts.csv');return c,overlap,paths

def coords(lon,lat,s):
 a,_,d=GEO.inv(np.full(len(lon),s.lon),np.full(len(lat),s.lat),np.asarray(lon),np.asarray(lat));a=np.radians(a-s.az);return d/1000*np.sin(a),d/1000*np.cos(a)
def forward(x,s):
 a=np.radians(s.az);E=x*np.cos(a);N=-x*np.sin(a);return GEO.fwd(np.full(len(x),s.lon),np.full(len(x),s.lat),np.degrees(np.arctan2(E,N)),np.hypot(E,N)*1000)[:2]
def sample(path,lon,lat,slab=False):
 with rasterio.open(path) as ds:
  l=np.asarray(lon)%360 if slab and ds.bounds.left>=0 else lon;return np.array([float(v[0]) if not np.ma.is_masked(v[0]) else np.nan for v in ds.sample(zip(l,lat),masked=True)])
def transect_atlas():
 g,ve,vn,tr,b,mask,t=data_grid();ix=g.pixel.to_numpy(int);e=pd.read_csv(D/'native_events.csv.gz');e=e[e['class'].isin(COLORS)&e.depth.ge(0)].copy();p=pd.read_csv(D/'profile_ids.csv');xx,yy,xy=[v.ravel()[ix] for v in t[10]];paths=[];rows=[];tables=[];edges=np.arange(-77.5,77.6,5);centres=(edges[:-1]+edges[1:])/2;dem=next((D/'context').glob('DEM*.tif'));slab=next((D/'context').glob('*dep*.grd'))
 fig,ax=plt.subplots(figsize=(5.8,7),layout='constrained');ax.imshow(np.where(mask,np.hypot(ve,vn),np.nan),extent=(b.left,b.right,b.bottom,b.top),cmap=SEQ,origin='upper');mapfmt(ax)
 for s in p.itertuples():
  l,a=forward(np.array([-75.,75.]),s);ax.plot(l,a,c='#43434B',lw=1.15);ax.text(l[1],a[1],s.profile,fontsize=7,bbox=dict(facecolor='white',alpha=.8,edgecolor='none',pad=1))
 paths.append(save(fig,'19_final_transect_locations'))
 for start in range(0,len(p),3):
  subset=p.iloc[start:start+3];fig,axs=plt.subplots(3,len(subset),figsize=(3.7*len(subset),8.6),squeeze=False,layout='constrained',sharex='col',gridspec_kw={'height_ratios':[.85,1.25,1.75]})
  for j,s in enumerate(subset.itertuples()):
   x,y=coords(g.lon.to_numpy(),g.lat.to_numpy(),s);a=np.radians(s.az);nn=np.cos(a)**2*xx+np.sin(a)**2*yy-2*np.cos(a)*np.sin(a)*xy; use=(abs(y)<=25)&(abs(x)<77.5);tmp=pd.DataFrame({'x':x[use],'nn':nn[use],'norm':g.norm10.to_numpy()[use]});tmp['bin']=pd.cut(tmp.x,edges,labels=centres,include_lowest=True);q=tmp.groupby('bin',observed=False).agg(n=('nn','size'),median=('nn','median'),q25=('nn',lambda v:v.quantile(.25)),q75=('nn',lambda v:v.quantile(.75)),norm=('norm','median')).reset_index();q.loc[q.n<3,['median','q25','q75','norm']]=np.nan;q['profile']=s.profile;tables.append(q)
   ex,ey=coords(e.longitude.to_numpy(),e.latitude.to_numpy(),s);sel=(abs(ey)<=25)&(abs(ex)<77.5);z=e.loc[sel].copy();z['x']=ex[sel];lon,lat=forward(centres,s);depth=-sample(slab,lon,lat,True);elev=sample(dem,lon,lat)/1000;depth[(depth<0)|(depth>700)]=np.nan;elev[(elev<-5)|(elev>10)]=np.nan
   ax=axs[0,j];ax.fill_between(centres,0,elev,color='#B7B19B');ax.plot(centres,elev,c='#777669',lw=.9);ax.set_title(s.profile);ax.set_ylabel('Elevation (km)')
   ax=axs[1,j];ax.fill_between(centres,q.q25.to_numpy(float),q.q75.to_numpy(float),color='#95B3B0',alpha=.45);ax.plot(centres,q['median'],c='#397C78',lw=1.5,label='Normal strain');ax.plot(centres,q.norm,c='#9B6D59',lw=1,ls='--',label='Magnitude');ax.axhline(0,c='.5',lw=.6);ax.set_ylabel('nstrain yr⁻¹');
   if j==0:ax.legend(frameon=False,fontsize=7)
   ax=axs[2,j]
   for reg,color in COLORS.items():
    w=z[z['class'].eq(reg)];ax.scatter(w.x,w.depth,s=4,c=color,alpha=.45,edgecolors='none',rasterized=True,label=reg.replace('_',' '))
   ax.plot(centres,depth,c='#3B6081',lw=1.25,label='Slab2');ax.set(xlim=(-77.5,77.5),ylim=(max(60,min(700,np.nanmax(z.depth) if len(z) else 60),np.nanmax(depth) if np.isfinite(depth).any() else 0)+10,0),xlabel='Distance (km)',ylabel='Depth (km)');
   if j==0:ax.legend(frameon=False,fontsize=6.5,loc='lower left')
   rows.append(dict(profile=s.profile,valid_bins=int((q.n>=3).sum()),records=len(z),upper_plate=int(z['class'].eq('upper_plate').sum()),interface=int(z['class'].eq('interface').sum()),intraslab=int(z['class'].eq('intraslab').sum()),unclassified=int(z['class'].eq('unclassified').sum())))
  paths.append(save(fig,f'20_transects_{start//3+1:02d}'))
 pd.concat(tables).to_csv(R/'recomputed_transect_bins.csv',index=False);summary=pd.DataFrame(rows);summary.to_csv(R/'recomputed_transect_support.csv',index=False);return summary,paths
