"""Matched edits, refinement and numerical chemistry controls on measured component groups."""
from jointfit import *
from motifs import graph,features
from chemistry import describe
from mixture import load_mixture,read
from itertools import combinations
import re
def exchange(m,commands):
 L,M,ids,G,_=graph(m);new=L.copy();seen=set()
 for s in commands:
  q=re.fullmatch(r'([GS])([1-9][0-9]*)\s*=\s*([A-Z][a-z]?)',s.strip())
  if not q or q[3] not in L:raise ValueError('Use S12=N for a site or G3=P for a group in the formula.')
  ii=G.get(int(q[2]),[]) if q[1]=='G' else [int(q[2])-1]
  if not ii or max(ii)>=len(L)or seen.intersection(ii):raise ValueError('Unknown or repeated site.')
  for i in ii:new[i]=q[3]
  seen.update(ii)
 out=copy.deepcopy(m);ed=[]
 for i,e in enumerate(new):
  if e!=L[i]:ed.append([i+1,L[i],e]);out.atoms[i].element=e
 if inventory(out)!=inventory(m):raise ValueError('Conserve unit cell counts. Required '+str(dict(inventory(m)))+' but given '+str(dict(inventory(out))))
 if not ed:raise ValueError('No changes.')
 return number(out),ed
def gate(u,v):
 return bool(v['work']-u['work']<=.003 and v['U_bounds']<=u['U_bounds'])
def greedy(m,r,a,cap=6):
 hist=[];original=m;M=r.matrix(a)
 for step in range(cap):
  el=typed(m);mult=mults(m)
  edges=[(i,j) for i,j in combinations(range(len(el)),2)if el[i] in ('C','N','O','F') and el[j] in ('C','N','O','F') and el[i]!=el[j]and mult[i]==mult[j]]
  if not edges:break
  h=r.h;ff={e:atomic_form_factor(e,r.q) for e in set(el)}
  B=[sum(np.exp(2j*np.pi*(h@pos))for pos,_ in unique_sites(m,x))*np.exp(-8*np.pi**2*r.q*x.u_iso)for x in m.atoms]
  f=structure_factors(m,h)
  def loss(v):return metric_from(np.sqrt(M@(abs(v)**2)),r.y)['L2']
  base=loss(f)
  trial=sorted((loss(f+(B[i]-B[j])*(ff[el[j]]-ff[el[i]])),i,j)for i,j in edges)
  fits=[]
  for coarse,i,j in trial[:3]:
   o=copy.deepcopy(m);o.atoms[i].element=el[j];o.atoms[j].element=el[i]
   x,_=fit_grouped(number(o),r,a,mode='review',fixed=True,refine_pop=False)
   v=loss(structure_factors(x,h))
   if bounds(x)<=bounds(m):fits.append((v,i,j,x))
  stop=not fits or min(fits)[0]>=base-1.e-6
  hist.append(dict(step=step+1,screened=len(edges),refits=min(3,len(edges)),L2=base,proposals=[[i+1,j+1,v]for v,i,j,x in fits],stop=bool(stop)))
  if stop:break
  m=min(fits)[-1]
 return m,hist
def rescue(m,r,s,a,remove):
 if not remove or len(remove)!=len(set(remove)) or min(remove)<=0 or max(remove)>len(m.atoms):raise ValueError('Use distinct independent site numbers.')
 if len(remove)>max(1,int(.42*len(m.atoms))):raise ValueError('Keep at least 58 percent of independent sites.')
 q=copy.deepcopy(m);q.atoms=[t for i,t in enumerate(q.atoms,1)if i not in remove]
 q,a=fit_grouped(number(q),r,a,steps=6,mode='grow')
 q,a=fill_subset(q,r,a,inventory(m))
 if inventory(q)!=inventory(m):raise ValueError('Growth did not close the unit cell inventory.')
 return polish_grouped(q,r,s,a,repeat=2)
