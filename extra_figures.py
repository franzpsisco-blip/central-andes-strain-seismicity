"""Final figures based on the actual V15 horizontal rasters and computed sensitivity tables."""
import argparse
from pathlib import Path
import numpy as np,pandas as pd,rasterio
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from andes_final_analysis import find,SOURCES,NAMES,SCALES

def main(root,out):
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
 cols=['#487F86','#AB735D','#776B91']; split={'PRIOR':('#87959f','o'),'CAL':('#B57F69','s'),'TEST':('#477E76','^')}
 def save(fig,name):
  for ext in ['pdf','png','svg']: fig.savefig(out/f'{name}.{ext}',dpi=450,bbox_inches='tight',pad_inches=.07)
  plt.close(fig)
 g=pd.read_csv(find(root,'native_geodetic.csv.gz')); gn=pd.read_csv(out/'gnss_verified_points.csv');fig,axs=plt.subplots(2,2,figsize=(7.7,7.2),layout='constrained',gridspec_kw={'height_ratios':[1.35,1]})
 for i,(comp,desc) in enumerate([('VE','East'),('VN','North')]):
  ax=axs[0,i];sc=axs[1,i]
  with rasterio.open(find(root,f'{comp}_V15*.tif')) as ds:
   a=ds.read(1,masked=True).astype(float).filled(np.nan);mask=np.zeros(a.size,bool);mask[g.pixel.to_numpy(int)]=True;a.ravel()[~mask]=np.nan;bound=ds.bounds
  im=ax.imshow(a,extent=[bound.left,bound.right,bound.bottom,bound.top],cmap='RdBu_r',vmin=-40,vmax=40,interpolation='nearest');ax.set(xlim=(-74,-64),ylim=(-27,-14),aspect=1/np.cos(np.deg2rad(21)));ax.set_title(f'{"ab"[i]}  {desc} velocity',loc='left',fontweight='bold');ax.set_xlabel('Longitude (°)');ax.set_ylabel('Latitude (°)')
  for k,(c,m) in split.items():
   q=gn[gn.split.eq(k)];ax.scatter(q.lon,q.lat,s=12,marker=m,facecolor=c,edgecolor='white',lw=.35);sc.scatter(q[comp+'_OBS'],q[comp+'_V15'],s=24,marker=m,color=c,edgecolor='white',lw=.4,label=k)
  obs=gn[comp+'_OBS'];pred=gn[comp+'_V15'];lo=np.floor(min(obs.min(),pred.min())/5)*5;hi=np.ceil(max(obs.max(),pred.max())/5)*5;sc.plot([lo,hi],[lo,hi],c='#aaa',lw=.8);sc.set(xlim=(lo,hi),ylim=(lo,hi),aspect='equal',xlabel='GNSS (mm/yr)',ylabel='V15 (mm/yr)');sc.set_title(f'{"cd"[i]}  {desc}: 54 stations',loc='left',fontweight='bold');sc.text(.03,.96,f'RMSE {np.sqrt(np.mean((pred-obs)**2)):.2f} mm/yr\nr = {obs.corr(pred):.2f}',transform=sc.transAxes,va='top',fontsize=8)
 fig.colorbar(im,ax=axs[0,:],shrink=.78,label='Signed velocity (mm/yr)');axs[1,1].legend(loc='lower right',frameon=False,fontsize=8);save(fig,'F0_signed_velocity_GNSS')
 r=pd.read_csv(out/'rank_robustness.csv').query("band=='transition' and reference=='occupied'");u=pd.read_csv(out/'velocity_error_scenario_summary.csv');fig,axs=plt.subplots(2,3,figsize=(10.4,6.5),sharex=True,sharey=True,layout='constrained')
 for i,(s,c) in enumerate(zip(SOURCES,cols)):
  a=r[r.source.eq(s)];b=a[a.scenario.eq('base')].sort_values('scale');ax=axs[0,i];ax2=axs[1,i]
  for label,q in a[~a.scenario.eq('base')].groupby('scenario'):
   q=q.sort_values('scale');ax.plot(q.scale,q.mean_percentile,c='#A4ACAA' if 'magnitude' not in label else '#B9967C',lw=1,alpha=.75,marker='.',ms=3)
  ax.errorbar(b.scale,b.mean_percentile,yerr=[(b.mean_percentile-b.bootstrap_low).clip(lower=0),(b.bootstrap_high-b.mean_percentile).clip(lower=0)],marker='o',c=c,capsize=3,lw=1.6)
  ax.set_title(f'{"abc"[i]}  {NAMES[s]}',loc='left',fontweight='bold');ax2.set_title(f'{"def"[i]}  Velocity perturbation',loc='left',fontweight='bold');ax2.plot(b.scale,b.mean_percentile,'o-',c='#333',lw=.8,ms=4,label='Original')
  for L,cc,offset,marker in [(10,'#568783',-.28,'s'),(30,'#B27B62',.28,'^')]:
   z=u[(u.source==s)&(u.correlation_length_km==L)].sort_values('scale');x=z.scale+offset;ax2.errorbar(x,z['median'],yerr=[z['median']-z.p05,z.p95-z['median']],c=cc,marker=marker,ls='none',capsize=3,label=f'{L} km correlation')
  for aa in [ax,ax2]:aa.axhline(50,c='#888',ls='--',lw=.7);aa.set_xticks(SCALES);aa.set_ylim(25,75)
  ax2.set_xlabel('Gaussian weighting scale (km)')
 axs[0,0].set_ylabel('Mean strain percentile');axs[1,0].set_ylabel('Mean strain percentile')
 axs[0,2].legend(handles=[Line2D([],[],color='#A4ACAA',label='Boundary shifts'),Line2D([],[],color='#B9967C',label='Magnitude thresholds'),Line2D([],[],color=cols[-1],marker='o',label='Original + block resampling')],frameon=False,fontsize=7,loc='upper right');axs[1,2].legend(frameon=False,fontsize=7,loc='lower right');save(fig,'F4_combined_sensitivity')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();main(a.root,a.out)
