from pathlib import Path
import os,sys,nbformat
from nbclient import NotebookClient
root=Path(__file__).resolve().parent
for p in [root/x for x in sys.argv[1:]] if len(sys.argv)>1 else sorted(root.glob('[0-9][0-9]_*.ipynb')):
    n=nbformat.read(p,4); NotebookClient(n,timeout=1800,kernel_name='python3',resources={'metadata':{'path':str(root)}}).execute();nbformat.write(n,p);print('Executed',p.name,flush=True)
