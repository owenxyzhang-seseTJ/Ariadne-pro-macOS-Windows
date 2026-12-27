"""Fit controller-defined coordination shells and optimize the remaining site scattering powers."""
from sortfit import *
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment
from itertools import combinations
from collections import defaultdict
from review import geom,neighbours
from chemistry import describe
from fragment import tetra
def eff(m,r,T,a,free,u=.030):
 # Continuous atomic-number surrogate from a damped expansion of the mixed structure amplitudes.
 n=len(r);h=np.vstack([r.hkl,r.hkl@T.T]);q=m.cell.stol_sq(h);fo=np.sqrt(np.maximum(r.intensity,0.))
 ref=structure_factors(m,h);old=[];C=[]
 for j in free:
  t=m.atoms[j];p=sum(np.exp(2j*np.pi*(h@point)) for point,_ in unique_sites(m,t))
  gq=atomic_form_factor(t.element,q)
  old.append(p*gq*np.exp(-8*np.pi**2*q*t.u_iso))
  C.append(p*gq/Z(t.element)*np.exp(-8*np.pi**2*q*(u if u is not None else np.clip(t.u_iso,.016,.051))))
 z=np.array([Z(m.atoms[j].element) for j in free],float);D=np.stack(C);ref=ref-sum(old);orig=z.copy()
 for step in range(4):
  f=ref+z@D;v,w=np.split(f,2);fc=np.sqrt((1.-a)*abs(v)**2+a*abs(w)**2)
  sc=fo@fc/max(fc@fc,1.e-10);J=((1-a)*(D[:,:n]*v.conj()).real+a*(D[:,n:]*w.conj()).real)/np.maximum(fc,1.e-8)
  A=J@J.T;damp=.05*np.mean(np.diag(A))
  dx=solve(A+np.eye(len(z))*damp,J@(fo/sc-fc),assume_a='pos',check_finite=False)
  z=np.clip(z+dx,.1,orig.max()*1.7+5.)
 return z
def shell_model(m,proposals,r,T,alpha):
 n=len(m.atoms);mol=copy.deepcopy(m);seen={};unit=len(m.operations)
 if np.any(mults(m)!=unit):raise ValueError('Shell fitting here requires general positions. Use the symmetry-aware tetrahedral rebuild or site edits for special positions.')
 start=Counter(typed(m));picks=set();planned=Counter()
 def assign(i,s):
  if i in seen:raise ValueError('Repeated center or conflicting shells.')
  if s not in start:raise ValueError('Element absent from input.')
  seen[i]=s;planned[s]+=1
  if planned[s]>start[s]:raise ValueError('Requested too many '+s+' positions')
  mol.atoms[i].element=s
 centers=[]
 for prop in proposals:
  for idx in prop['sites']:
   i=int(idx)-1
   if i<0 or i>=n:raise ValueError('Invalid center number.')
   assign(i,prop['element']);mol.atoms[i].u_iso=.022;centers.append((i,prop))
 if not centers:raise ValueError('Give at least one center.')
 protected=set(seen);history=[]
 for i,q in centers:
  p=mol.atoms[i].frac;X=[];index=[]
  for j,t in enumerate(m.atoms):
   if j in seen:continue
   pts=orbit(t.frac,m.operations);dif=pts-p;dif-=np.rint(dif);dv=dif@m.cell.matrix.T
   X.append(dv[np.argmin(np.linalg.norm(dv,axis=1))]);index.append(j)
  X=np.array(X);D=np.linalg.norm(X,axis=1)
  shell=[(g['element'],float(g['distance'])) for g in q['ligands'] for _ in range(int(g['number']))]
  if not shell:continue
  if any(e not in start or not 1.0<ell<4. for e,ell in shell):raise ValueError('Use available species and physical distances.')
  if len(shell)>len(X):raise ValueError('Too many neighbours.')
  label=[a for a,b in shell];dist=np.array([b for a,b in shell]);z=np.array([Z(t) for t in label])
  effz=np.array([Z(m.atoms[j].element)*np.exp(-11*(m.atoms[j].u_iso-.028)) for j in index])
  method=q['shape'];coord=None
  if method in ['octahedral','tetrahedral']:
   k0=6 if method=='octahedral' else 4
   if len(shell)!=k0 or max(dist)-min(dist)>.05 or len(set(label))!=1:raise ValueError('For a regular template specify a single ligand type and the corresponding coordination.')
   rr=np.mean(dist);ids=np.where(abs(D-rr)<.33)[0]
   if len(ids)<2:raise ValueError('Too few neighbours to orient a rigid shell.')
   opts=[]
   for x,y in combinations(ids,2):
    n1=X[x]/D[x];n2=X[y]/D[y];dot=n1@n2
    if abs(dot-(0. if k0==6 else -1./3.))>.38:continue
    u=n2-n1*dot;u/=np.linalg.norm(u);Q=np.array([n1,u,np.cross(n1,u)])
    if k0==6:R=np.r_[Q,-Q]
    else:
     b=np.array([1.,-1.,0.]);b/=np.linalg.norm(b)
     a0=tetra[0];b=tetra[1]-(tetra[1]@a0)*a0;b/=np.linalg.norm(b)
     R=tetra@np.array([a0,b,np.cross(a0,b)]).T@Q
    for _ in range(3):
     cost=cdist(rr*R,X);a1,ix=linear_sum_assignment(np.minimum(cost,.7)**2)
     ok=cost[a1,ix]<.42
     if ok.sum()<2:break
     u1,_,v1=np.linalg.svd(R[ok].T@X[ix[ok]])
     R=R@u1@v1
    score=np.sum(np.minimum(cdist(rr*R,X).min(axis=1),.5)**2)
    opts.append((score,R))
   if not opts:raise ValueError('Regular coordination unsupported by current geometry.')
   coord=min(opts,key=lambda t:t[0])[1]*rr
   cost=cdist(coord,X)
   loss=np.minimum(cost,.6)**2+.00002*(effz-z[:,None])**2
   # Only unmatched vertices may displace a weak distal peak.
   loss+=np.where(cost>.60,.001*np.maximum(effz,0),0.)
  elif method=='free':
   cost=abs(D[None,:]-dist[:,None])
   loss=(cost/.125)**2+.72*((effz[None,:]-z[:,None])/np.maximum(z[:,None]*.29,1.0))**2
  else:raise ValueError('Choose free, octahedral or tetrahedral.')
  l,ix=linear_sum_assignment(loss)
  for j,u in zip(l,ix):
   nt=index[u];assign(nt,label[j])
   if coord is not None:
    goal=p+m.cell.to_fractional(coord[j]);mol.atoms[nt].frac=goal%1.
   elif cost[j,u]>.41:raise ValueError('Free shell not supported at the supplied radius.')
   mol.atoms[nt].u_iso=.032 if Z(label[j])<12 else .024
   history.append(dict(center=i+1,id=nt+1,element=label[j],before=float(D[u]),ideal=float(dist[j])))
 free=[j for j in range(n) if j not in seen]
 remain=list((start-planned).elements())
 if len(free)!=len(remain):raise ValueError('Composition error in suggestions')
 if free:
  effective=eff(mol,r,T,alpha,free)
  for j,e in zip(np.array(free)[np.argsort(effective)],sorted(remain,key=Z)):
   v=mol.atoms[j];v.element=e;v.u_iso=.032
 assert inventory(mol)==inventory(m)
 return number(mol),dict(locked_types={str(i+1):v for i,v in seen.items()},placed=history)
def cycle(m,r,s,T,al,fixed,iterations,folder,name,log):
 folder.mkdir(exist_ok=True,parents=True);counts=inventory(m)
 keep=set(int(j)-1 for j in fixed)
 if not fixed and len(set(mults(m)))>1:raise ValueError('Multiple multiplicities need symmetry-preserving edits.')
 best=np.inf;res=None;start=copy.deepcopy(m)
 for it in range(iterations+1):
  m,al,_=fit(m,r,T,al,steps=14,mode='full')
  z=dict(**metrics(m,r,s,T,al),**geom(m))
  log.append(dict(round=it,**z));tag=name+'_r'+str(it)
  write_structure(m,folder/(tag+'.json'));dump(folder/(tag+'.metrics'),dict(tag=tag,**z))
  print(tag,round(z['work'],5),round(z['sel'],5),coherence(m),flush=True)
  if z['sel']<best:best=z['sel'];res=(copy.deepcopy(m),al)
  if it==iterations:break
  free=[i for i in range(len(m.atoms)) if i not in keep];est=eff(m,r,T,al,free,.031 if it%2==0 else None)
  weight=dict(zip(free,est));nb=neighbours(m);rm=set()
  for i,bonds in enumerate(nb):
   for j,d in bonds:
    if d>1.05:break
    if j in rm or i in rm or i==j:continue
    ids=[k for k in (i,j) if k not in keep]
    if ids:rm.add(min(ids,key=lambda u:weight[u]))
  rm.update(i for i,z0 in weight.items() if z0<2.6 or (z0<4.9 and (m.atoms[i].u_iso>.105 or nb[i][0][1]>2.03)))
  rm=sorted(rm,key=lambda i:weight[i])[:max(5,len(m.atoms)//5)]
  swap=sorted([i for i in free if i not in rm],key=lambda i:weight[i])
  L=sorted([m.atoms[i].element for i in free],key=Z)
  for i,e in zip(swap,L[len(rm):]):
   v=m.atoms[i];old=v.element;v.element=e
   if old!=e:v.u_iso=float(np.clip(v.u_iso+np.log(Z(e)/Z(old))/11.,.012,.063))
  if not rm:continue
  backup=copy.deepcopy(m)
  ids=[j for j in range(len(m.atoms)) if j not in rm]
  m.atoms=[m.atoms[i] for i in ids];number(m)
  m,al,_=fit(m,select_work(r,m.cell,4500),T,al,steps=5,mode='full')
  pts,h=map_peaks(m,r,T,al,style=it%3)
  add(m,counts,pts,limit=len(rm)+2,minsep=1.13,sp=False)
  if inventory(m)!=counts:break
  arr=backup.atoms
  for i,t in zip(ids+rm,m.atoms):arr[i]=t
  m.atoms=arr;number(m)
  assert all(m.atoms[int(k)-1].element==e for k,e in fixed.items())
 m,al=res
 x=refit(m,r,T,al)
 return x,al
