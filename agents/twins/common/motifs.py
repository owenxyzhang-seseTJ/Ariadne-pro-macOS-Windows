"""Second-pass chemical representation. Only starting coordinates, work observations and selection are readable."""
from chemistry import *
import networkx as nx
from scipy.optimize import linear_sum_assignment
from collections import Counter,defaultdict
from itertools import groupby
import re
light={'C','N','O','F'}
def link(x,y,d):
 if x in light and y in light:return d<=1.79
 if g.Element(x).is_metal or g.Element(y).is_metal:
  # A single radius for all masked sites prevents their tentative labels from specifying edges.
  ra=.71 if x in light else g.Element(x).covalent_r
  rb=.71 if y in light else g.Element(y).covalent_r
  return d<=min(3.27,ra+rb+.48)
 return d<=2.25
def graph(m):
 L=typed(m);n=len(L);M=mults(m);nb=neighbours(m)
 mask=lambda t: 'X' if t in light else t
 bonds=[[(j,d) for j,d in links if link(L[i],L[j],d)] for i,links in enumerate(nb)]
 color=[(mask(e),int(M[i])) for i,e in enumerate(L)]
 def paint(c):
  index={};return [index.setdefault(v,len(index)+1) for v in c]
 ids=paint(color)
 for _ in range(n):
  new=paint([(ids[i],tuple(sorted(ids[j] for j,d in ls))) for i,ls in enumerate(bonds)])
  if new==ids:break
  ids=new
 groups={h:[j for j in range(n) if ids[j]==h] for h in sorted(set(ids))}
 return L,M,ids,groups,bonds
def features(m):
 L,M,ids,groups,bonds=graph(m)
 mat=m.cell.matrix
 # Use symmetry copies to calculate the full local stereochemistry for each light site.
 xyz=np.vstack([np.array([q[0] for q in unique_sites(m,a)]) for a in m.atoms])%1
 im=np.array(list(product(range(-1,2),repeat=3)))
 tree=cKDTree((xyz[None]+im[:,None]).reshape(-1,3)@mat.T)
 p=np.array([a.frac%1 for a in m.atoms])@mat.T
 _,ix=tree.query(p,k=19)
 lines=[]
 for h,I in groups.items():
  i=I[0];v=[str(L[j])+str(j+1) for j in I];mark='G'+str(h)
  edges=defaultdict(list);angs=[]
  for j in I:
   for a,d in bonds[j]:edges[ids[a]].append(d)
   n=min(4,len(bonds[j]))
   if 2<=n and L[j] in light:
    u=tree.data[ix[j,1:n+1]]-p[j]
    u/=np.linalg.norm(u,axis=1)[:,None]
    angs.append(sorted(np.arccos(np.clip((u@u.T)[np.triu_indices(n,1)],-1.,1.))*180/np.pi))
  links=[]
  for el,ds in sorted(edges.items()):
   q=len(ds)//len(I)
   links.append(('' if q==1 else str(q)+'x')+'G%d@%.3f'%(el,np.mean(ds)))
  txt=mark+' '+('X' if L[i] in light else L[i])+' ['+','.join(v)+'] x'+str(M[i])+' U='+','.join('%.4f'%m.atoms[j].u_iso for j in I)+' : '+' '.join(links)
  if angs:txt+=' angles '+','.join('%.1f'%a for a in np.mean(angs,axis=0))
  if len(I)>1 and len(set(L[j] for j in I))>1:
   txt+=' | individual '+ ' / '.join(str(j+1)+' '+','.join('G%d@%.3f'%(ids[a],f) for a,f in bonds[j]) for j in I)
  lines.append(txt)
 return lines
def changes(m,commands):
 L,M,ids,G,_=graph(m);new=L.copy()
 valid=[]
 for change in commands:
  z=re.fullmatch(r'([GS])([1-9][0-9]*)\s*=\s*([CNOF])',change.strip())
  if not z:raise ValueError('Use G1=N or S12=C.')
  valid.append((z[1],int(z[2]),z[3]))
 if len(set((a,i) for a,i,e in valid))!=len(valid):raise ValueError('Duplicate group or site.')
 for kind,i,e in sorted(valid):
  ip=G.get(i,[]) if kind=='G' else [i-1]
  if not ip or max(ip)>=len(L) or any(L[j] not in light for j in ip):raise ValueError('Only the listed X groups and their light sites are editable.')
  for j in ip:new[j]=e
 if Counter(zip(M,L))!=Counter(zip(M,new)):
  totals=[]
  for j in sorted(set(M)):
   count=lambda T:dict(Counter(t for i,t in enumerate(T) if t in light and M[i]==j))
   totals.append(dict(multiplicity=int(j),expected=count(L),submitted=count(new)))
  raise ValueError('Please rebalance. '+str(totals))
 return apply(m,[f'{j+1}={e}' for j,e in enumerate(new) if e!=L[j]])
def majority(m):
 L,M,ids,G,_=graph(m)
 edits=[]
 for val in sorted(set(M)):
  J=[i for i,z in enumerate(L) if z in light and M[i]==val]
  if not J:continue
  C=np.array([[1.-sum(L[r]==L[j] for r in G[ids[i]])/len(G[ids[i]])+1.e-6*(L[i]!=L[j]) for j in J] for i in J])
  _,match=linear_sum_assignment(C)
  for i,j in zip(J,match):
   if L[i]!=L[J[j]]:edits.append(f'{i+1}={L[J[j]]}')
 return apply(m,edits)
def specs2(spec,info):
 return [spec('motifs','Anonymous periodic contact groups, geometry and provisional labels for one crystal.'),spec('vote','Commit one whole-crystal chemical assignment and test the diffraction gate.',changes=dict(type='array',items=dict(type='string'),maxItems=180),evidence=info)]
def dispatch2(k,d,name,a):
 d0,meta,c,sg,r,s,cmd,T=order(k)
 target=W/'revision'/k;target.mkdir(parents=True,exist_ok=True)
 p=target/'confirm.json';p0=target/'input.json';lock=json.loads((d/'lock.json').read_text())
 if lock['reported']!='candidate':raise ValueError('No positional submission.')
 if p.exists():return {'locked':k}
 m=read_structure(d/'before.json')
 if name=='motifs':
  ele=typed(m);mu=mults(m)
  rec=dict(case=k,formula=meta['formula'],Z=meta['Z'],space_group=meta['sg'],counts_unit_cell=meta['counts'],counts_by_site_multiplicity={str(n):dict(Counter(t for i,t in enumerate(ele) if mu[i]==n)) for n in sorted(set(mu))},key='X masks C/N/O/F. Each group lists provisional symbol+ID, x multiplicity per site, Uiso in A^2, neighbours as group@mean distance (A), sorted angles in degrees. A repeated contact such as 2xG5 is per central site. S denotes a site override.',groups=features(m))
  if not p0.exists():dump(p0,rec)
  return rec
 if not p0.exists():raise ValueError('Call motifs first.')
 prop,edits=changes(m,a['changes'])
 twin=lock['alpha'];bef=metrics(m,r,s,T,twin)
 def score2(model,edits,tag):
  if edits:model=refit(model,r,T,twin)
  aft=metrics(model,r,s,T,twin);passed=aft['work']-bef['work']<=.003 and bounds(model)<=bounds(m)
  write_structure(model,target/(tag+'_trial.json'))
  out=model if passed else m
  write_structure(out,target/(tag+'.json'));write_structure(out,target/(tag+'.cif'))
  return dict(edits=edits,trial=aft,delta=aft['work']-bef['work'],action='keep' if not edits else ('accept' if passed else 'reject'))
 res=score2(prop,edits,'graph');num=score2(*majority(m),'majority')
 locked(p,dict(case=k,alpha=twin,tag=lock['tag'],changes=a['changes'],evidence=a['evidence'],before=bef,graph=res,majority=num))
 return dict(locked=k,action=res['action'],n_edits=len(edits))
