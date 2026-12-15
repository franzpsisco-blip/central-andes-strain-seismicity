"""Early support-selected E-W corridors: late-record sensitivity, not independent prospective validation."""
import argparse, importlib.util, tempfile, zipfile
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
spec=importlib.util.spec_from_file_location('joint',Path(__file__).with_name('02_joint_analysis.py'));j=importlib.util.module_from_spec(spec);spec.loader.exec_module(j)

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,required=True);p.add_argument('--audit',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--dpi',type=int,default=600);a=p.parse_args();tmp=None
 if a.input.is_file():
    tmp=tempfile.TemporaryDirectory();root=Path(tmp.name)
    with zipfile.ZipFile(a.input) as z:
        for f in z.infolist():
            if not (root/f.filename).resolve().is_relative_to(root.resolve()):raise ValueError('Unsafe archive path')
        z.extractall(root)
 else:root=a.input
 tr,shape,mask,e,n,t,ext=j.grid(root);g=pd.read_csv(a.audit/'native_geodetic.csv.gz').sort_values('pixel').reset_index(drop=True);assert np.array_equal(g.pixel,np.flatnonzero(mask));ev=pd.read_csv(a.audit/'native_events.csv.gz',low_memory=False);ev.time=pd.to_datetime(ev.time,format='mixed',utc=True)
 sel=pd.read_csv(a.out/'regional_corridor_screen.csv');sel=sel[sel.selected].sort_values(['lat','source'],ascending=[False,True]);rows=[]
 for idx,r in enumerate(sel.itertuples(index=False),1):
    s={'lon':r.lon,'lat':r.lat,'az':0.};gx,gy=j.coords(s,g.lon,g.lat);q=ev[ev.source.eq(r.source)&ev['class'].eq('upper_plate')&ev.depth.ge(0)&ev.longitude.between(r.lon-1.6,r.lon+1.6)&ev.latitude.between(r.lat-1.6,r.lat+1.6)].copy();q['x'],q['y']=j.coords(s,q.longitude,q.latitude);q=q[q.x.abs().lt(52.5)];cut={j.PE:2023,j.CH:2020,j.AT:2022}[r.source]
    for half in [15,25,50]:
      for k in j.SCALES:
        prof=j.profile(g,gx,gy,t[k][0][mask],half);v=prof['median'].to_numpy();valid=np.isfinite(v)
        for rule in ['absolute','equal_flanks','higher_flank']:
          pg=j.mass(v,rule);mg=j.qmass(pg)
          for period in ['early','late']:
            z=q[(q.time.dt.year.lt(cut) if period=='early' else q.time.dt.year.ge(cut))&q.y.abs().le(half)].copy();z=z[valid[np.digitize(z.x,j.EDGES)-1]]
            for w in ['record','pixel']:
              u=z if w=='record' else z.groupby('pixel',as_index=False).agg(x=('x','median'));h=j.bins(u);ms=j.qmass(h) if h.sum()>=10 and np.count_nonzero(h)>=3 else np.nan
              rows.append(dict(corridor=f'R{idx}',source=r.source,lat=r.lat,lon=r.lon,period=period,half_km=half,scale_km=k,background=rule,weighting=w,records=len(z),pixels=z.pixel.nunique(),valid_bins=int(valid.sum()),geodetic_median=mg,seismic_median=ms,offset=ms-mg))
 d=pd.DataFrame(rows);d.to_csv(a.out/'regional_corridor_offsets.csv',index=False)
 # Show full late sensitivities as ranges, not confidence intervals.
 main=d.query("half_km==25 and scale_km==10 and background=='equal_flanks' and weighting=='record'"); fig=plt.figure(figsize=(183/25.4,4.6)); ma=fig.add_axes([.075,.20,.35,.73]); ax=fig.add_axes([.54,.25,.43,.61]);ax.axvline(0,c=j.GREY,lw=.7,ls='--');ax.grid(axis='x',color='#e4e8e3',lw=.5);labs=[]
 for y,(key,q) in enumerate(main.groupby('corridor',sort=False)):
    r=q.iloc[0];labs.append(f'{key} · {abs(r.lat):g}°S');c=j.COL[r.source]
    v=d[(d.corridor==key)&d.period.eq('late')].offset.dropna();
    if len(v):ax.hlines(y,v.min(),v.max(),color=c,lw=2,alpha=.5)
    for period,marker,dy in [('early','o',-.12),('late','s',.12)]:
      z=q[q.period.eq(period)].iloc[0]
      if np.isfinite(z.offset):ax.scatter(z.offset,y+dy,s=25,marker=marker,facecolor=c if period=='late' else 'white',edgecolor=c,lw=.8,zorder=3)
 # Map the late geodetic/seismic medians on the actual regional tensor grid.
 mag=np.sqrt(t[10][0]**2+t[10][1]**2+2*t[10][2]**2);mag[~mask]=np.nan
 im=ma.imshow(mag,extent=ext,origin='upper',cmap=j.CM,vmin=0,vmax=150,interpolation='nearest',rasterized=True)
 bounds=(g.lon.min()-.3,g.lon.max()+.3,g.lat.min()-.3,g.lat.max()+.3);j.frame(ma,bounds);ma.set_title('a  Later median locations');ma.legend(handles=[Line2D([],[],ls='',marker='o',mfc='white',mec=j.INK,label='Geodetic',ms=4),Line2D([],[],ls='',marker='s',color=j.INK,label='Seismic',ms=4)],loc='upper right',fontsize=5.8,frameon=True,facecolor='white',framealpha=.9)
 for r in main[main.period.eq('late')].itertuples():
    if not np.isfinite(r.offset):continue
    ss={'lon':r.lon,'lat':r.lat,'az':0.};col=j.COL[r.source]
    lo,la=j.forward(ss,[-52.5,52.5,52.5,-52.5,-52.5],[-25,-25,25,25,-25]);ma.plot(lo,la,color='white',lw=1.3,zorder=2);ma.plot(lo,la,color=j.INK,lw=.6,zorder=3)
    xx,yy=j.forward(ss,[r.geodetic_median,r.seismic_median],[0,0]);ma.plot(xx,yy,color='white',lw=2.5,zorder=4);ma.plot(xx,yy,color=col,lw=1.2,zorder=5);ma.scatter(xx[:1],yy[:1],s=18,marker='o',facecolor='white',edgecolor=j.INK,lw=.7,zorder=6);ma.scatter(xx[1:],yy[1:],s=19,marker='s',facecolor=col,edgecolor='white',lw=.5,zorder=6);ma.annotate(r.corridor,(r.lon,r.lat),xytext=(5,5),textcoords='offset points',fontsize=6.8,weight='bold',bbox=dict(fc='white',ec='none',pad=.4),zorder=7)
 ca=fig.add_axes([.095,.151,.31,.012]);cb=fig.colorbar(im,cax=ca,orientation='horizontal',extend='max',ticks=[0,50,100,150]);cb.set_label('Tensor norm (nstrain/yr)',fontsize=6.5)
 ax.set_yticks(range(len(labs)),labs);ax.invert_yaxis();ax.set_xlim(-105,105);ax.set_xlabel('Signed east–west separation (km)');ax.set_title('b  Early and later separation');fig.legend(handles=[Line2D([],[],ls='',marker='o',mfc='white',mec=j.INK,label='Early records'),Line2D([],[],ls='',marker='s',color=j.INK,label='Later records'),Line2D([],[],color=j.GREY,lw=2,label='Later sensitivity range'),Line2D([],[],ls='',marker='o',color=j.COL[j.PE],label='Peru GJI',ms=4),Line2D([],[],ls='',marker='o',color=j.COL[j.CH],label='Chile ESSD',ms=4),Line2D([],[],ls='',marker='o',color=j.COL[j.AT],label='Atacama TEMP',ms=4)],loc='lower center',bbox_to_anchor=(.5,.005),ncol=3,fontsize=6.2);j.save(fig,a.out,'FigS_Regional_corridor_sensitivity',a.dpi)
 print(main.round(2).to_string(index=False))
if __name__=='__main__':main()
