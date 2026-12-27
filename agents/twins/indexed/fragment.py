"""Infer tetrahedral substructures from the Kimi Code decision and work density.
No element or bond-length targets are hardcoded. Only ordered experimental models enter.
"""
from itertools import combinations
from scipy.spatial.transform import Rotation
from orbit import *
from review import rows,geom,neighbours
tetra=np.array([[1.,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1]])/np.sqrt(3.)
def tetra_groups(m,i,ligand,dist,pts,score):
 c=m.cell;pos=m.atoms[i].frac;mat=c.matrix;ops=m.operations
 dv=pts-pos;dv-=np.rint(dv);dv=dv@mat.T
 h=np.linalg.norm(dv,axis=1)
 ids=np.where(abs(h-dist)<.37)[0][:22]
 if len(ids)<3:return []
 candidates=[];mult=len(orbit(pos,ops));sym=len(ops)//mult
 if sym==3:
  coord=np.array([0.,0.,1.])
  for sgn in [-1,1]:
   for angle in np.arange(0.,120,4):
    u=np.arange(3)*2*np.pi/3+np.deg2rad(angle)
    vec=np.vstack([sgn*coord,np.stack([np.cos(u)*np.sqrt(8)/3,np.sin(u)*np.sqrt(8)/3,np.full(3,-sgn/3)],axis=-1)])
    candidates.append((vec,vec[:2]))
 elif sym==1:
  for comb in combinations(ids,3):
   v=dv[list(comb)];vec=v/np.linalg.norm(v,axis=1)[:,None]
   if max(abs((vec@vec.T)[np.triu_indices(3,1)]+1/3))>.32:continue
   A,_,B=np.linalg.svd(tetra[:3].T@vec);basis=tetra@A@B
   candidates.append((basis,basis))
 else:return []
 vals=[]
 for full,rep in candidates:
  diff=np.linalg.norm(full[:,None,:]*dist-dv[ids][None],axis=-1)
  w=np.max(np.exp(-.5*(diff/.22)**2)*score[ids][None]/score.max(),axis=1)
  key=w.sum()+.8*min(w)
  vals.append((key,full,rep))
 best=[]
 for key,vec,rep in sorted(vals,key=lambda x:-x[0]):
  if any(np.linalg.norm(vec[:,None]-q[None],axis=2).min(1).max()<.21 for _,q,_ in best):continue
  best.append((key,vec,rep))
  if len(best)>=10:break
 out=[]
 for key,_,rep in best:
  atoms=[Atom(ligand+str(z+1),ligand,pos+c.to_fractional(v*dist),u_iso=.018) for z,v in enumerate(rep)]
  out.append((key,atoms))
 return out
def tensor(m,atoms,h):
 w=copy.deepcopy(m);w.atoms=atoms;number(w)
 return structure_factors(w,h)
def pack(m,gps,r,T,al,beam=128):
 c=m.cell;sub=select_work(r,c,1900);h=sub.hkl;hh=np.vstack([h,h@T.T]);fo=np.sqrt(sub.intensity.clip(0))
 B=structure_factors(m,hh)
 F=[[tensor(copy.deepcopy(m),copy.deepcopy(atoms),hh) for _,atoms in alt] for alt in gps]
 pool=[(0,[],B)]
 for j,alternatives in enumerate(F):
  trial=[]
  for _,index,base in pool:
   both=np.stack(alternatives)+base
   f1,f2=np.split(both,2,axis=1)
   fc=np.sqrt((1-al)*abs(f1)**2+al*abs(f2)**2)
   ratio=fc@fo/np.sum(fc*fc,axis=1);v=np.linalg.norm(ratio[:,None]*fc-fo,axis=1)
   for a,q in enumerate(v):trial.append((q,index+[a],both[a].copy()))
  pool=sorted(trial,key=lambda t:t[0])[:beam]
 return [(float(q/np.linalg.norm(fo)),ix) for q,ix,_ in pool]
def run(k,seed=0,limit=4):
 d,meta,c,sg,r,s,a,T=order(k);act=json.loads((d/'decision.json').read_text());assert act['route']=='fragment' and act['coordination']==4 and act['geometry']=='tetrahedron'
 cen=act['center'];ligand=act['ligand'];dist=act['distance'];al=act['minor'];counts=meta['counts'];folder=d/'models'
 screenrows=[u for u in rows(d) if not u['tag'].startswith(('fg','patch','sym'))]
 z=screenrows[seed];m=read_structure(folder/(z['tag']+'.json'))
 print('input',z['tag'],act,flush=True)
 # Retain the high-scattering anchors, erase all their ligands and other sites for the fragment experiment.
 m.atoms=[t for t in m.atoms if t.element==cen];number(m)
 m0=copy.deepcopy(m);pts,score=map_peaks(m,r,T,al)
 gps=[tetra_groups(m,i,ligand,dist,pts,score) for i in range(len(m.atoms))]
 print('orientations',[len(v) for v in gps],flush=True)
 if min(map(len,gps))==0:return
 pool=pack(m,gps,r,T,al)
 print('beam',pool[:6],flush=True)
 fits=[];sub=select_work(r,c,2300)
 for j,(q,config) in enumerate(pool[:20]):
  f=copy.deepcopy(m0)
  for group,t in zip(gps,config):f.atoms.extend(copy.deepcopy(group[t][1]))
  number(f)
  f,aa,_=fit(f,sub,T,al,10,'grow')
  value=metric_from(amps(f,sub.hkl,T,aa),sub.intensity)['L2']
  fits.append((value,j,f,aa))
 fits.sort(key=lambda e:e[0])
 print('refined',[(round(v,5),j) for v,j,_,_ in fits[:8]],flush=True)
 for rank,(score,j,f,aa) in enumerate(fits[:limit]):
  tag=f'fg{seed}_{rank}';write_structure(f,folder/(tag+'_core.json'))
  print('core',tag,inventory(f),geom(f),flush=True)
  m2,al2=grow(f,r,T,aa,counts,style=rank%2)
  if inventory(m2)!=counts:continue
  v,m2,al2=recycle(m2,r,T,al2,counts,steps=5)
  print('full',tag,geom(m2),flush=True)
  res=save(folder,tag,m2,r,s,T,al2)
  if res['work']<.125 and not res['U_high'] and geom(m2)['shortest_A']>1.0 and geom(m2)['isolated_CN']==0:break
if __name__=='__main__':run(sys.argv[1],*map(int,sys.argv[2:]))
