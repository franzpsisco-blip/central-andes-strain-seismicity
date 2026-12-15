"""Matched full-native-area comparison near selected volcanic reference centres.
No assumption that earthquakes are volcanic; no detection model, no hazard claims.
"""
import argparse,importlib.util,json
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
sp=importlib.util.spec_from_file_location('interior',Path(__file__).with_name('07_interior_volcanic.py'));iv=importlib.util.module_from_spec(sp);sp.loader.exec_module(iv);j=iv.j;st=iv.st

def nearest(g,centres):
 dist=np.full(len(g),np.inf);which=np.full(len(g),'',dtype=object)
 for r in centres.itertuples():
  _,_,d=j.GEO.inv(np.full(len(g),r.lon),np.full(len(g),r.lat),g.lon.to_numpy(),g.lat.to_numpy());d=d/1000;sel=d<dist;dist[sel]=d[sel];which[sel]=r.name
 return dist,which

def interval(blocks):
 # Leave one latitude sector out: a descriptive geographical leverage range.
 if len(blocks)<3:return np.nan,np.nan
 a=blocks[['num','den']].to_numpy(float);tot=a.sum(0);z=(tot[0]-a[:,0])/(tot[1]-a[:,1]);return np.min(z),np.max(z)

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--audit',type=Path,required=True);p.add_argument('--interior',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--dpi',type=int,default=600);a=p.parse_args();o=a.out;o.mkdir(parents=True,exist_ok=True)
 g=pd.read_csv(a.audit/'native_geodetic.csv.gz');e=pd.read_csv(a.audit/'native_events.csv.gz',low_memory=False);e.time=pd.to_datetime(e.time,format='mixed',utc=True);e['day']=e.time.dt.floor('D');e['mag']=pd.to_numeric(e.magnitude_reported,errors='coerce');e['mt']=e.magnitude_type_reported.fillna('UNKNOWN').str.upper();v=pd.read_csv(a.interior/'volcanic_reference_centres.csv');g['distance'],g['nearest']=nearest(g,v);g['sector']=np.floor(-g.lat).astype(int);g['slabbin']=np.floor(g.slab/25);g['longitude_band']=pd.cut(g.lon,[-180,-69.5,-68.25,180],labels=['western','transition','interior'],right=False)
 # Global in the study area: all native pixels, not a selected set of hotspots.
 rows=[]
 for (sec,band),q in g.groupby(['sector','longitude_band'],observed=True):
  for k in (5,10,20):
   for metric in ('norm','short','ext','shear','dilat'):
    lo,med,hi=iv.wq(q[f'{metric}{k}'],q.area);rows.append(dict(sector=sec,longitude_band=band,scale=k,metric=metric,pixels=len(q),area_km2=q.area.sum()*.02**2*111.132*111.320,q25=lo,median=med,q75=hi))
 full=pd.DataFrame(rows);full.to_csv(o/'longitude_latitude_tensor_summary.csv',index=False)
 e=e.merge(g[['pixel','distance','nearest','sector','slabbin','longitude_band']],on='pixel',validate='many_to_one');e=e[e.depth.between(0,700,inclusive='left')&e['class'].isin(iv.REGS)].copy();e['slab_conflict']=e['class'].eq('intraslab')&np.isfinite(e.slab+e.slab_unc)&(e.depth<e.slab-np.maximum(15,e.slab_unc));e['depth_band']=pd.cut(e.depth,[0,15,30,80,150,700],right=False)
 e.groupby(['source','class','sector','longitude_band','depth_band'],observed=True).agg(records=('pixel','size'),pixels=('pixel','nunique'),slab_conflicts=('slab_conflict','sum')).reset_index().to_csv(o/'longitude_latitude_seismic_support.csv',index=False)
 e.groupby(['source','class'],observed=True).agg(records=('pixel','size'),slab_conflicts=('slab_conflict','sum'),shallow=('depth',lambda x:(x<30).sum())).reset_index().to_csv(o/'published_class_depth_consistency.csv',index=False)
 # Reference is only near+far pixels within matched latitude/slab strata, excluding intermediate distances.
 # Equal-stratum-area weighting for near/far tensor contrast; record/pixel/day weighting for events.
 geo=[];seis=[];detail=[];stratum=['sector','slabbin'];
 for radius in (15,25,40):
  far_lo=2*radius;far_hi=4*radius;gg=g[g.distance.le(radius)|g.distance.between(far_lo,far_hi)].dropna(subset=['slabbin']).copy();gg['near']=gg.distance.le(radius);stats=gg.groupby(stratum+['near']).agg(area=('area','sum'),pixels=('pixel','size')).unstack('near');stats.columns=[f'{n}_{str(flag).lower()}' for n,flag in stats.columns];stats=stats.dropna();stats=stats[(stats.pixels_true>=20)&(stats.pixels_false>=20)].reset_index();stats['pnear']=stats.area_true/(stats.area_true+stats.area_false);stats['matchweight']=stats[['area_true','area_false']].min(axis=1);gg=gg.merge(stats[stratum+['pnear','matchweight']],on=stratum,validate='many_to_one');ee=e[e.distance.le(radius)|e.distance.between(far_lo,far_hi)].merge(stats[stratum+['pnear']],on=stratum,validate='many_to_one');ee['near']=ee.distance.le(radius)
  for k in (5,10,20):
   for metric in ('norm','short','ext','shear','dilat'):
    z=[]
    for (sec,sb),q in gg.groupby(stratum):
     near=q[q.near];far=q[~q.near];mn=iv.wq(near[f'{metric}{k}'],near.area)[1];mf=iv.wq(far[f'{metric}{k}'],far.area)[1];w=q.matchweight.iloc[0];z.append(dict(sector=sec,slabbin=sb,near=mn,far=mf,num=(mn-mf)*w,den=w))
    z=pd.DataFrame(z);blocks=z.groupby('sector')[['num','den']].sum();lo,hi=interval(blocks);val=z.num.sum()/z.den.sum();geo.append(dict(radius_km=radius,far_lo=far_lo,far_hi=far_hi,scale=k,metric=metric,contrast=val,leave_sector_low=lo,leave_sector_high=hi,strata=len(z),latitude_blocks=len(blocks)));detail.extend(dict(radius_km=radius,scale=k,metric=metric,**r) for r in z.to_dict('records'))
  for (src,reg),q in ee.groupby(['source','class']):
   policies={'all':q,'ML_ge_2.5':q[q.mt.eq('ML')&q.mag.ge(2.5)],'depth_lt30':q[q.depth.lt(30)],'depth_ge150':q[q.depth.ge(150)]}
   if src==j.AT:policies['strict_location']=q[q.qc_atacama.eq(True)]
   if reg=='intraslab':policies['slab_consistent']=q[~q.slab_conflict&np.isfinite(q.slab+q.slab_unc)]
   for policy,qq in policies.items():
    for weight in ('record','pixel','pixel_day'):
     # Pixel-centre membership consistently used for all weights, not arbitrary first event coordinates.
     x=qq if weight=='record' else qq.drop_duplicates(['pixel']+(['day'] if weight=='pixel_day' else []));n=len(x);npix=x.pixel.nunique();value=lo=hi=np.nan;nb=0;obs=ref=np.nan
     if n>=30 and npix>=10:
      x=x.assign(delta=x.near.astype(float)-x.pnear);blocks=x.groupby('sector').delta.agg(num='sum',den='size');value=100*x.delta.mean();lo,hi=interval(blocks);lo*=100;hi*=100;nb=len(blocks);obs=100*x.near.mean();ref=100*x.pnear.mean()
     seis.append(dict(radius_km=radius,far_lo=far_lo,far_hi=far_hi,source=src,regime=reg,policy=policy,weight=weight,observations=n,pixels=npix,near_share_pp=obs,matched_area_share_pp=ref,departure_pp=value,leave_sector_low=lo,leave_sector_high=hi,latitude_blocks=nb))
 ge=pd.DataFrame(geo);se=pd.DataFrame(seis);ge.to_csv(o/'volcano_matched_tensor_contrast.csv',index=False);se.to_csv(o/'volcano_matched_seismic_share.csv',index=False);pd.DataFrame(detail).to_csv(o/'volcano_matched_strata.csv',index=False)
 # Main diagnostic: geographic reference, not a causal mechanism test.
 fig,axs=plt.subplots(1,2,figsize=(183/25.4,4.5));fig.subplots_adjust(left=.22,right=.97,top=.91,bottom=.18,wspace=.42);ax,bx=axs;colors=['#756583','#3B7770','#A66A54'];y=np.arange(5);labs=['Norm','Shortening','Extension','Shear','Dilatation'];ax.axvline(0,color=iv.GREY,lw=.65,ls='--');bx.axvline(0,color=iv.GREY,lw=.65,ls='--')
 for i,k in enumerate((5,10,20)):
  q=ge[(ge.radius_km==25)&(ge.scale==k)].set_index('metric').reindex(['norm','short','ext','shear','dilat']);yp=y+(i-1)*.18;ax.scatter(q.contrast,yp,s=21,color=colors[i],label=f'{k} km',zorder=4);ax.hlines(yp,q.leave_sector_low,q.leave_sector_high,color=colors[i],lw=1)
 ax.set_yticks(y,labs);ax.set_ylim(4.6,-.6);ax.set_xlabel('Near − far strain (nstrain/yr)');ax.set_title('a  Matched tensor contrast');ax.legend(loc='lower left',fontsize=6.1);ax.grid(axis='x',alpha=.2)
 q=se.query("radius_km==25 and policy=='all' and weight=='pixel'").dropna(subset=['departure_pp']);q=q.sort_values(['source','regime']);yy=np.arange(len(q));
 for i,r in enumerate(q.itertuples()):
  c=iv.RC[r.regime];bx.scatter(r.departure_pp,i,color=c,s=23,zorder=3);bx.hlines(i,r.leave_sector_low,r.leave_sector_high,color=c,lw=1)
 bx.set_yticks(yy,[f'{st.NAME[r.source]} · {r.regime.replace("_plate","").replace("unclassified","unclass.")}' for r in q.itertuples()],fontsize=6.0);bx.set_ylim(len(q)-.5,-.5);bx.set_title('b  Seismic share vs matched area');bx.set_xlabel('Near-centre departure (pp)');bx.grid(axis='x',alpha=.2)
 for aa in axs:aa.xaxis.set_major_locator(MaxNLocator(4))
 fig.text(.5,.045,'25 km near · 50–100 km far   |   Lines: leave-one-latitude-sector-out range',ha='center',fontsize=6.1,color=iv.GREY);j.save(fig,o,'Fig11_Matched_volcanic_proximity',a.dpi)
 assert ge.strata.gt(0).all() and se.departure_pp.dropna().between(-100,100).all();print('MATCHED VOLCANIC COMPLETE',len(ge),len(se),flush=True)
if __name__=='__main__':main()
