"""Depth-resolved geodetic-seismic synthesis; descriptive conditional spatial tests.
Uses audited native pixels; no catalogue pooling, no earthquake rates, no Mw conversion.
Run after 01_prepare_and_audit.py. Outputs 2 figures and complete sensitivity tables.
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from pyproj import Transformer, Geod
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator
from scipy.stats import rankdata

PE='PERU_GJI_2026'; CH='CHILE_ESSD_2026'; AT='ATACAMA_TEMP'; OSC='OSC'; US='USGS_2018_2025'
SOURCES=[PE,CH,AT,OSC,US]; NAME=dict(zip(SOURCES,['Peru GJI','Chile ESSD','Atacama TEMP','Bolivia OSC','USGS']))
CLASSES=['upper_plate','interface','intraslab']; RC={'upper_plate':'#A66A54','interface':'#3B7770','intraslab':'#756583','unclassified':'#546D82'}
CN={'upper_plate':'Upper plate','interface':'Interface','intraslab':'Intraslab','unclassified':'Unclassified'}
SC=[5,10,20]; MET=['norm','short','ext','shear']; ABS=[0,20,40,80,150,300,700]; REL=[-700,-80,-40,-20,0,20,40,80,700]
GEO=Geod(ellps='WGS84'); TX=Transformer.from_crs(4326,'+proj=laea +lat_0=-21 +lon_0=-68 +datum=WGS84 +units=m',always_xy=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7.5,'axes.labelsize':7.5,'axes.titlesize':8,'axes.titleweight':'bold','axes.titlelocation':'left','axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,'axes.edgecolor':'#9ba69f','xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':6.8,'legend.frameon':False,'pdf.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white'})

def weights(q,mode):
    if mode=='record': return q
    return q.drop_duplicates(['pixel']+(['day'] if mode=='pixel_day' else []))

def block_interval(q,col,km=50):
    # Resample whole occupied spatial blocks; descriptive, conditional on fixed ranks.
    b=q.groupby([np.floor(q.X/km),np.floor(q.Y/km)])[col].agg(['sum','count'])
    if len(b)<8 or len(q)<30:return np.nan,np.nan,len(b)
    rng=np.random.default_rng(20261213);i=rng.integers(len(b),size=(999,len(b)))
    v=b['sum'].to_numpy()[i].sum(1)/b['count'].to_numpy()[i].sum(1)
    return *np.quantile(v,[.025,.975]),len(b)

def area_rank(a,g,col):
    # Reference: all occupied tectonic pixels of same catalogue, fixed before QC/magnitude subset.
    p=a[['pixel']].drop_duplicates().merge(g[['pixel','area','lat','slab',col]],on='pixel',validate='one_to_one').dropna()
    p['latbin']=np.floor(p.lat);p['slabbin']=np.floor(p.slab/25); parts=[]
    for _,q in p.groupby(['latbin','slabbin']):
        if len(q)<10:continue
        w=q.groupby(col).area.sum().sort_index();r=(w.cumsum()-.5*w)/w.sum();q=q.copy();q['rank_pp']=100*(q[col].map(r)-.5);parts.append(q[['pixel','rank_pp']])
    return pd.concat(parts,ignore_index=True) if parts else pd.DataFrame({'pixel':pd.Series(dtype=int),'rank_pp':pd.Series(dtype=float)})

def trend(q,depth):
    # One representative depth per occupied pixel and class. Spearman-like within-stratum
    # rank correlation, not a causal coefficient. Center both ranks inside strata.
    p=q.groupby(['pixel','latbin','slabbin'],as_index=False).agg(z=(depth,'median'),r=('rank_pp','first'),X=('X','first'),Y=('Y','first')).dropna()
    pieces=[]
    for _,b in p.groupby(['latbin','slabbin']):
        if len(b)<10 or b.z.nunique()<3 or b.r.nunique()<3:continue
        b=b.copy();u=rankdata(b.z);v=rankdata(b.r);u=(u-u.mean())/u.std();v=(v-v.mean())/v.std();b['uv']=u*v;pieces.append(b)
    if not pieces:return np.nan,np.nan,np.nan,0,0
    p=pd.concat(pieces);lo,hi,nb=block_interval(p,'uv',50);return p.uv.mean(),lo,hi,len(p),nb

def evaluate(g,ev,out):
    eligible=ev.depth.between(0,700,inclusive='left') & ((ev.source.isin([PE,CH,AT])&ev['class'].isin(CLASSES))|ev.source.isin([OSC,US]))
    e=ev[eligible].copy();e.loc[e.source.isin([OSC,US]),'class']='unclassified';e['day']=e.time.dt.floor('D')
    e=e.merge(g[['pixel','lon','lat','slab','slab_unc']],on='pixel',suffixes=('','_grid'),validate='many_to_one');e['latbin']=np.floor(e.lat);e['slabbin']=np.floor(e.slab_grid/25)
    x,y=TX.transform(e.lon.to_numpy(),e.lat.to_numpy());e['X']=x/1000;e['Y']=y/1000
    e['mag']=pd.to_numeric(e.magnitude_reported,errors='coerce');e['mt']=e.magnitude_type_reported.fillna('UNKNOWN').astype(str).str.upper()
    mag=e.groupby(['source','mt'],dropna=False).mag.agg(n='size',known='count',min='min',median='median',max='max').reset_index();mag.to_csv(out/'magnitude_inventory.csv',index=False)
    rows=[];trends=[];latrows=[];support=[]
    for src in SOURCES:
        base=e[e.source.eq(src)].copy(); print('Depth audit',NAME[src],len(base),flush=True)
        policies={'all':np.ones(len(base),bool)}
        if src in (PE,CH,AT,OSC): policies['ML_ge_2.5']=base.mt.eq('ML')&base.mag.ge(2.5)
        if src==AT:policies['strict']=base.qc_atacama.eq(True)
        for k in SC:
            for metric in MET:
                col=f'{metric}{k}';rk=area_rank(base,g,col);a=base.merge(rk,on='pixel',validate='many_to_one')
                for pol in policies:
                    if pol=='all':b=a
                    elif pol=='strict':b=a[a.qc_atacama.eq(True)]
                    else:b=a[a.mt.eq('ML')&a.mag.ge(2.5)]
                    for cls,c in b.groupby('class'):
                        for typ,depth,edges in [('absolute','depth',ABS),('slab_relative','slab_relative',REL)]:
                            # Depth offsets relative to Slab2 are vertical, not signed normal distances.
                            c=c.dropna(subset=[depth]).copy();c['depthbin']=pd.cut(c[depth],edges,right=False,labels=False)
                            if k==10:
                                v,lo,hi,n,nb=trend(c,depth);trends.append(dict(source=src,classification=cls,policy=pol,metric=metric,coordinate=typ,rho_within_stratum=v,low50=lo,high50=hi,pixels=n,blocks50=nb))
                            for ib in range(len(edges)-1):
                                z=c[c.depthbin.eq(ib)];
                                for w in ['pixel','pixel_day','record']:
                                    q=weights(z,w);n=len(q)
                                    if n<10:continue
                                    lo,hi,nb=block_interval(q,'rank_pp',50) if w=='pixel' else (np.nan,np.nan,0)
                                    l2,h2,nb2=block_interval(q,'rank_pp',100) if w=='pixel' and k==10 else (np.nan,np.nan,0)
                                    rows.append(dict(source=src,classification=cls,policy=pol,scale=k,metric=metric,coordinate=typ,depth_lo=edges[ib],depth_hi=edges[ib+1],weighting=w,n=n,records=len(z),pixels=z.pixel.nunique(),mean_rank_departure_pp=q.rank_pp.mean(),low50=lo,high50=hi,blocks50=nb,low100=l2,high100=h2,blocks100=nb2))
                        if k==10 and pol=='all':
                            for lat,z in c.groupby('latbin'):
                                q=weights(z,'pixel');
                                if len(q)>=10:latrows.append(dict(source=src,classification=cls,latitude_s=-lat-.5,metric=metric,n_pixels=len(q),n_events=len(z),median_depth=z.depth.median(),mean_rank_departure_pp=q.rank_pp.mean()))
                if k==10 and metric=='norm':support.append(dict(source=src,eligible_records=len(base),eligible_pixels=base.pixel.nunique(),ranked_records=len(a),ranked_pixels=a.pixel.nunique()))
    d=pd.DataFrame(rows);t=pd.DataFrame(trends);l=pd.DataFrame(latrows);d.to_csv(out/'depth_rank_sensitivity.csv',index=False);t.to_csv(out/'within_stratum_depth_trends.csv',index=False);l.to_csv(out/'latitude_rank_profiles.csv',index=False);pd.DataFrame(support).to_csv(out/'depth_support_audit.csv',index=False)
    return d,t,l,e

def screen(g,e,out):
    # Regional fixed E–W grid, chosen by support only (no strain amplitude, offset, or outcome).
    # Candidate intervals overlap: do not count them as independent tests.
    rows=[];edges=np.arange(-52.5,53,5);cent=(edges[1:]+edges[:-1])/2
    for lat in np.arange(-26.5,-14.4,1):
        for lon in np.arange(-71.5,-65.4,.5):
            a=g[g.lat.between(lat-.7,lat+.7)&g.lon.between(lon-.8,lon+.8)]
            if len(a)<63:continue
            def coords(q,xname,yname):
                x=q[xname].to_numpy();y=q[yname].to_numpy();az,_,d=GEO.inv(np.full(len(q),lon),np.full(len(q),lat),x,y);return d*np.sin(np.deg2rad(az))/1000,d*np.cos(np.deg2rad(az))/1000
            x,y=coords(a,'lon','lat');p=np.histogram(x[abs(y)<=25],edges)[0];valid=p>=3;west=int(valid[cent<=-35].sum());east=int(valid[cent>=35].sum())
            if valid.sum()<16 or min(west,east)<2:continue
            b=e[e.latitude.between(lat-.7,lat+.7)&e.longitude.between(lon-.8,lon+.8)&e['class'].eq('upper_plate')].copy();x,y=coords(b,'longitude','latitude');b['x']=x;b['y']=y;b=b[b.y.abs().le(25)&b.x.abs().lt(52.5)].copy();b=b[valid[np.digitize(b.x,edges)-1]]
            for src in [PE,CH,AT]:
                z=b[b.source.eq(src)];cut={PE:2023,CH:2020,AT:2022}[src];early=z[z.time.dt.year.lt(cut)];late=z[z.time.dt.year.ge(cut)]
                h=np.histogram(early.x,edges)[0];h2=np.histogram(late.x,edges)[0]
                rows.append(dict(source=src,lon=lon,lat=lat,az=0,valid_bins=int(valid.sum()),west_bins=west,east_bins=east,early_records=len(early),early_occupied=int(np.count_nonzero(h)),late_records=len(late),late_occupied=int(np.count_nonzero(h2)),early_pixels=early.pixel.nunique(),late_pixels=late.pixel.nunique(),eligible=bool(len(early)>=30 and np.count_nonzero(h)>=5 and early.pixel.nunique()>=10)))
    r=pd.DataFrame(rows);r['selected']=False
    # one support-ranked candidate per source in each 2-degree latitudinal zone; no late outcomes used in ranking
    r['zone']=np.floor(-r.lat/2).astype(int)*2
    for _,q in r[r.eligible].groupby(['source','zone']):
        idx=q.sort_values(['early_occupied','early_pixels','valid_bins','lon','lat'],ascending=[False,False,False,True,True]).index[0];r.loc[idx,'selected']=True
    r.to_csv(out/'regional_corridor_screen.csv',index=False);return r

def save(fig,out,name,dpi):
    for ext in ('png','pdf','svg','tif'):
        kw={'pil_kwargs':{'compression':'tiff_lzw'}} if ext=='tif' else {};fig.savefig(out/f'{name}.{ext}',dpi=dpi,**kw)
    plt.close(fig)

def figures(d,t,l,r,out,dpi):
    q=d[(d.policy=='all')&(d.metric=='norm')&(d.scale==10)&(d.weighting=='pixel')]
    fig,axs=plt.subplots(2,3,figsize=(183/25.4,6.8),sharey=True);fig.subplots_adjust(left=.105,right=.98,top=.94,bottom=.20,hspace=.55,wspace=.19)
    for i,typ in enumerate(['absolute','slab_relative']):
      edges=ABS if i==0 else REL
      labels=[f'{a}–{b}' for a,b in zip(edges[:-1],edges[1:])]
      for j,src in enumerate([PE,CH,AT]):
        ax=axs[i,j];ax.axhline(0,color='#83908a',lw=.65,ls='--');ax.grid(axis='y',color='#e5e9e5',lw=.5);ax.set_axisbelow(True)
        for ci,cls in enumerate(CLASSES):
          z=q[(q.source==src)&(q.classification==cls)&(q.coordinate==typ)].sort_values('depth_lo');xx=np.array([edges.index(v) for v in z.depth_lo])+(ci-1)*.22
          for x,v in zip(xx,z.itertuples()):
            if np.isfinite(v.low50+v.high50):ax.vlines(x,v.low50,v.high50,color=RC[cls],lw=.85)
            ax.scatter(x,v.mean_rank_departure_pp,s=14+min(22,5*np.log10(v.pixels)),marker=['o','s','D'][ci],facecolor=RC[cls] if np.isfinite(v.low50) else 'none',edgecolor=RC[cls],lw=.75,zorder=4)
        ax.set_title(f'{chr(97+i*3+j)}  {NAME[src]}');ax.set_xticks(range(len(labels)),labels,rotation=50,ha='right',fontsize=6);ax.set_xlim(-.55,len(labels)-.45);ax.yaxis.set_major_locator(MaxNLocator(5));ax.set_xlabel(('Hypocentral depth (km)' if i==0 else 'Vertical offset from Slab2 (km)') if j==1 else '')
      axs[i,0].set_ylabel('Strain rank departure (pp)')
    fig.legend(handles=[Line2D([],[],ls='',marker=m,color=RC[c],label=CN[c],ms=4.5) for c,m in zip(CLASSES,['o','s','D'])]+[Line2D([],[],ls='',marker='o',mfc='none',mec='#546D82',label='Insufficient blocks for interval',ms=4.5)],loc='lower center',bbox_to_anchor=(.5,.015),ncol=2,fontsize=6.7)
    save(fig,out,'Fig05_Depth_conditioned_strain',dpi)
    # Regional atlas: no rates and no pooled sources; latitudinal contrasts and support screening.
    fig,axs=plt.subplots(1,3,figsize=(183/25.4,4.8),sharey=True);fig.subplots_adjust(left=.11,right=.98,top=.91,bottom=.17,wspace=.28)
    cols={PE:'#3B7770',CH:'#756583',AT:'#A36E59',OSC:'#A66A54',US:'#546D82'}
    for ax,cls,title in zip(axs[:2],['upper_plate','intraslab'],['a  Upper plate','b  Intraslab']):
        ax.axvline(0,color='#87928b',lw=.65,ls='--');ax.grid(axis='y',color='#e5e9e5',lw=.5)
        for src in [PE,CH,AT]:
            z=l[(l.source==src)&(l.classification==cls)&(l.metric=='norm')];ax.scatter(z.mean_rank_departure_pp,z.latitude_s,c=cols[src],s=10+5*np.log10(z.n_pixels),label=NAME[src],edgecolor='white',lw=.35)
        ax.set_title(title);ax.set_xlabel('Strain rank (pp)');ax.xaxis.set_major_locator(MaxNLocator(4))
    ax=axs[2];ax.set_title('c  New corridor support');sel=r[r.selected]
    for src,dx in zip([PE,CH,AT],[-.14,0,.14]):
        z=sel[sel.source==src];ax.scatter(z.early_records,z.lat.abs()+dx,c=cols[src],s=23,marker='o');ax.scatter(z.late_records,z.lat.abs()+dx,edgecolor=cols[src],s=23,marker='s',facecolor='none');
        for p in z.itertuples():ax.plot([max(1,p.early_records),p.late_records],[abs(p.lat)+dx]*2,c=cols[src],lw=.65,alpha=.7)
    ax.set_xscale('symlog',linthresh=1);ax.set_xlabel('Recorded upper-plate events');axs[0].set_ylabel('Latitude (°S)');axs[0].set_ylim(27,14)
    fig.legend(handles=[Line2D([],[],ls='',marker='o',color=cols[s],label=NAME[s],ms=4) for s in [PE,CH,AT]]+[Line2D([],[],ls='',marker='o',color='#546D82',label='Early selection',ms=4),Line2D([],[],ls='',marker='s',mfc='none',mec='#546D82',label='Later support',ms=4)],loc='lower center',bbox_to_anchor=(.5,.015),ncol=3,fontsize=6.5)
    save(fig,out,'Fig06_Regional_strain_and_support',dpi)
    # Separate OSC and USGS (unclassified), both absolute and relative depth, no tectonic attribution.
    fig,axs=plt.subplots(2,2,figsize=(183/25.4,5.3),sharey=True);fig.subplots_adjust(left=.105,right=.98,top=.94,bottom=.18,hspace=.62,wspace=.24)
    for i,typ in enumerate(['absolute','slab_relative']):
        edges=ABS if i==0 else REL
        for j,src in enumerate([OSC,US]):
            ax=axs[i,j];z=q[(q.source==src)&(q.coordinate==typ)];ax.axhline(0,color='#83908a',lw=.65,ls='--');ax.grid(axis='y',color='#e5e9e5',lw=.5)
            for v in z.itertuples():
                x=edges.index(v.depth_lo)
                if np.isfinite(v.low50+v.high50):ax.vlines(x,v.low50,v.high50,color=cols[src],lw=.9)
                ax.scatter(x,v.mean_rank_departure_pp,s=22,facecolor=cols[src] if np.isfinite(v.low50) else 'none',edgecolor=cols[src],lw=.85)
            ax.set_xticks(range(len(edges)-1),[f'{a}–{b}' for a,b in zip(edges[:-1],edges[1:])],rotation=35,ha='right',fontsize=6.2);ax.set_title(f'{chr(97+i*2+j)}  {NAME[src]}');ax.set_xlabel('Depth (km)' if i==0 else 'Vertical distance to Slab2 (km)')
        axs[i,0].set_ylabel('Strain rank (pp)')
    save(fig,out,'FigS_Depth_unclassified',dpi)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--audit',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--dpi',type=int,default=600);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    g=pd.read_csv(a.audit/'native_geodetic.csv.gz');ev=pd.read_csv(a.audit/'native_events.csv.gz',low_memory=False);ev.time=pd.to_datetime(ev.time,format='mixed',utc=True);assert ev.pixel.isin(g.pixel).all()
    d,t,l,e=evaluate(g,ev,a.out);r=screen(g,e,a.out);figures(d,t,l,r,a.out,a.dpi)
    print('Completed',len(d),'depth rows;',len(t),'trends;',int(r.selected.sum()),'support-ranked corridors.',flush=True)
if __name__=='__main__':main()
