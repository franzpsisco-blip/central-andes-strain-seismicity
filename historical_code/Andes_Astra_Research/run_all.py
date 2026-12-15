"""Andes research runner. Run all or individual scientific modules; Python 3.10+."""
import argparse, hashlib, json, subprocess, sys
from pathlib import Path
STAGES=('audit','local','depth','regional','release','interior','volcanic','atlas')
def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--input',type=Path,default=Path('D:/ANDES_STAGE2_INPUTS_COMPLETE.zip'))
 p.add_argument('--out',type=Path,default=Path('D:/ANDES_ASTRA_RESULTS'))
 p.add_argument('--dpi',type=int,default=600);p.add_argument('--stage',choices=('all',)+STAGES,default='all')
 p.add_argument('--profiles',nargs='+',default=['all']);p.add_argument('--replace',action='store_true',help='Permit explicit rerun in existing stage folder (never deletes inputs).')
 a=p.parse_args();root=a.out.resolve();src=a.input.resolve();here=Path(__file__).resolve().parent
 if not src.exists():p.error(f'Input not found: {src}')
 if a.dpi<72:p.error('DPI must be >=72')
 if a.stage=='all' and root.exists() and any(root.iterdir()) and not a.replace:p.error(f'Output exists: {root}; choose a fresh --out directory.')
 root.mkdir(parents=True,exist_ok=True)
 if src.is_file():
  h=hashlib.sha256()
  with src.open('rb') as f:
   for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
  manifest=root/'input_sha256.json';digest=h.hexdigest()
  if manifest.exists() and json.loads(manifest.read_text())['sha256']!=digest:p.error('Input hash differs; use new output directory.')
  manifest.write_text(json.dumps({'file':str(src),'sha256':digest},indent=2))
 audit=root/'01_audit';local=root/'02_joint_results';depth=root/'03_depth_regional';regional=root/'04_systematic_regional';release=root/'05_release';interior=root/'06_interior_volcanic';volc=root/'07_volcanic_partitioning';atlas=root/'08_profile_atlas'
 def need(*paths):
  for path in paths:
   if not path.exists():p.error(f'Prerequisite missing: {path}. Run its preceding stage first.')
 def invoke(script,*args):subprocess.run([sys.executable,str(here/script),*map(str,args)],check=True)
 selected=STAGES if a.stage=='all' else (a.stage,)
 for stage in selected:
  target=dict(audit=audit,local=local,depth=depth,regional=regional,release=release,interior=interior,volcanic=volc,atlas=atlas)[stage]
  if target.exists() and any(target.iterdir()) and not a.replace:p.error(f'Stage output exists: {target}; use --replace intentionally or a new --out.')
  if stage!='audit':need(audit/'native_events.csv.gz',audit/'native_geodetic.csv.gz')
  print('STAGE:',stage,flush=True)
  if stage=='audit':invoke('01_prepare_and_audit.py','--input',src,'--out',audit)
  elif stage=='local':invoke('02_joint_analysis.py','--input',src,'--audit',audit,'--out',local,'--dpi',a.dpi)
  elif stage=='depth':
   invoke('03_depth_and_regional.py','--audit',audit,'--out',depth,'--dpi',a.dpi)
   invoke('04_corridor_holdout.py','--input',src,'--audit',audit,'--out',depth,'--dpi',a.dpi)
  elif stage=='regional':invoke('05_systematic_tectonic.py','--input',src,'--audit',audit,'--out',regional,'--dpi',a.dpi)
  elif stage=='release':
   need(regional/'systematic_distribution_metrics.csv');invoke('06_release_audit.py','--out',root)
  elif stage=='interior':
   need(regional/'systematic_sections.csv');invoke('07_interior_volcanic.py','--input',src,'--audit',audit,'--regional',regional,'--out',interior,'--dpi',a.dpi)
  elif stage=='volcanic':
   need(interior/'volcanic_reference_centres.csv');invoke('08_volcanic_partitioning.py','--audit',audit,'--interior',interior,'--out',volc,'--dpi',a.dpi)
  elif stage=='atlas':
   need(interior/'all_P_sections.csv');invoke('09_profile_atlas.py','--input',src,'--audit',audit,'--sections',interior/'all_P_sections.csv','--out',atlas,'--profiles',*a.profiles,'--dpi',a.dpi)
 print('COMPLETE:',root,flush=True)
if __name__=='__main__':main()
