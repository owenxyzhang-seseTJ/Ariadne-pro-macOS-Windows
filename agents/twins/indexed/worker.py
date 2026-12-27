"""Numerical action library. No per-case branches. Jobs run inside the study folder."""
import os
os.environ.update(OMP_NUM_THREADS="1",OMP_WAIT_POLICY="PASSIVE")
from orbit import *
from review import rows
from chemistry import refit,describe,apply
from motifs import graph,features,changes
from hybrid import attempt
from pathlib import Path
def pool(d):
 return rows(d) if (d/'models').exists() else []
def work(k,spec):
 d,meta,c,sg,r,s,order0,T=order(k);method=spec['strategy'];al=spec['minor'];counts=meta['counts'];d0=d/'models'
 d0.mkdir(exist_ok=True)
 if method in ('project','project_restart'):
  from project import projection_run
  projection_run(k,spec['law'],al,'joint',d/method,d0,0 if method=='project' else 8)
 elif method=='orbit':run(k)
 elif method=='dual':
  from dual import Dual
  Dual(k).generate()
 elif method=='many_orbits':
  heavy=max(counts,key=Z);classes=decompose(counts[heavy],mesh(c,list(sg.operations()),36).keys(),6)
  if not classes:raise ValueError('Cannot partition the heavy sites')
  for j,cls in enumerate(classes[:3]):
   depth=min(7,len(cls))
   if depth==1 and j==0:continue
   grid=48 if len(classes)==1 else 36
   run(k,j,depth,grid,5 if depth==2 else (3 if j<2 else 2))
   if len(classes)==1 and depth>2 and (not pool(d) or pool(d)[0]['sel']>.18):run(k,j,depth,36,3)
  if not pool(d) or (len(classes)==1 and len(classes[0])==1):
   run(k,0,1,48,4)
 elif method=='phase_restart':
  from restart import Restart
  from freephase import Free
  Restart(k).build()
  Free(k).build(12,100,240)
  if not pool(d) or pool(d)[0]['sel']>.18:Free(k).build(48,120,620)
 elif method=='free_origin':
  from sparse import Sparse
  if sg.is_centrosymmetric():
   Sparse(k,1.26).seek(60,210,650)
  elif sg.number==4:
   from flip import Flip
   for count,start,steps,over in [(20,2110,1000,1.14),(18,2410,1250,1.58),(45,2310,1300,1.45)]:
    Flip(k,over).seek(count,start,steps)
    if pool(d) and pool(d)[0]['sel']<.18:break
  else:Sparse(k,1.19).seek(55,310,570)
 elif method=='regrow':
  from strong import progress
  if max(map(Z,counts))<=36 and pool(d)[0]['sel']>.18 and sg.is_centrosymmetric():
   from sparse import Sparse
   Sparse(k,1.16).seek(35,210,380)
  progress(k)
 elif method=='tetrahedron':
  from fragment import run as frag
  if max(map(Z,counts))<=20 and pool(d)[0]['sel']>.18 and sg.is_centrosymmetric():
   from sparse import Sparse
   Sparse(k,1.19).seek(35,210,430)
  for seed in range(min(2,len(pool(d)))):
   try:frag(k,seed,4)
   except Exception:traceback.print_exc()
 elif method=='density':
  from sparse import Sparse
  Sparse(k,1.19).seek(35,210,430)
 else:raise ValueError('Unrecognized numerical action')
if __name__=='__main__':work(sys.argv[1],json.loads(Path(sys.argv[2]).read_text()))
