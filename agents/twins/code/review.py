from physics import *
from scipy.spatial import cKDTree
from itertools import product
from datetime import datetime,timezone
from pathlib import Path
def tool_specs(spec,info,stage):
 if stage=='verify':
  from motifs import specs2
  return specs2(spec,info)
 if stage=='rebuild':
  return [spec('inspect','Read measured-data diagnostics and the ranked de novo candidates on work and selection.'),
          spec('choose','Commit one next action for this case.',action=dict(type='string',enum=['review','multiple_orbits','phase_restart','density_rebuild']),evidence=info)]
 if stage=='resolve':
  from diagnose import tools
  return tools(spec,info)
 from chemistry import specs
 return specs(spec,info,stage)
def neighbours(m):
 x=np.array([a.frac for a in m.atoms])%1
 xyz=[];ix=[]
 for i,a in enumerate(m.atoms):
  sites=unique_sites(m,a)
  for p,_ in sites:xyz.append(p%1);ix.append(i)
 xyz=np.array(xyz)
 im=np.array(list(product(range(-1,2),repeat=3)))
 mat=m.cell.matrix
 tree=cKDTree((xyz[None]+im[:,None]).reshape(-1,3)@mat.T)
 dist,ii=tree.query(x@mat.T,k=min(18,len(xyz)*27))
 return [[(ix[int(q)%len(ix)],float(v)) for v,q in zip(z[1:],j[1:])] for z,j in zip(dist,ii)]
def geom(m):
 nb=neighbours(m)
 return dict(shortest_A=round(min(d[0][1] for d in nb),3),close_under_0_95=sum(d[0][1]<.95 for d in nb),isolated_CN=sum(a.element in ('C','N') and d[0][1]>1.85 for a,d in zip(m.atoms,nb)))
def rows(d):
 out=[]
 for f in sorted((d/'models').glob('*.metrics')):
  z=json.loads(f.read_text())
  m=read_structure(f.with_suffix('.json'));z.update(geom(m))
  out.append(z)
 return sorted(out,key=lambda x:x['sel'])
def compact(z):
 return {k:(round(v,5) if isinstance(v,float) else v) for k,v in z.items() if k!='s_F'}
def locked(path,obj):
 if not path.exists():
  with path.open('x') as f:json.dump(dict(obj,utc=datetime.now(timezone.utc).isoformat()),f,indent=2)
 return json.loads(path.read_text())
def handle(k,d,name,a,stage):
 if stage=='verify':
  from motifs import dispatch2
  return dispatch2(k,d,name,a)
 if stage=='rebuild':
  f=d/'pool1.json'
  if name=='inspect':
   if not f.exists():dump(f,rows(d))
   data=json.loads((d/'screen.json').read_text())
   return dict(observations=data,initial=json.loads((d/'order.json').read_text()),candidates=[compact(z) for z in json.loads(f.read_text())[:4]])
  if name=='choose':
   if not f.exists():raise ValueError('Call inspect first.')
   if a['action'] not in ('review','multiple_orbits','phase_restart','density_rebuild'):raise ValueError('Select a listed action.')
   return locked(d/'reorder.json',a)
 if stage=='resolve':
  from diagnose import use
  return use(k,d,name,a)
 from chemistry import dispatch
 return dispatch(k,d,name,a,stage)
