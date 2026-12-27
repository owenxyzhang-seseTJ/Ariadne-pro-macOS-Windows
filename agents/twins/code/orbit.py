"""Direct-space mixed-domain heavy orbit seeding and residual growth."""
from physics import *
from scipy.ndimage import maximum_filter
from scipy import fft
import sys,traceback
def mesh(c,ops,n):
 x=np.indices((n,)*3).reshape(3,-1).T
 code=np.stack([((x@np.array(o.rot).T+n*np.array(o.tran))//o.DEN)%n@np.array([n*n,n,1]) for o in ops])
 rep=np.unique(code.min(0));u=np.sort(code[:,rep],axis=0).T
 count=1+np.sum(u[:,1:]!=u[:,:-1],axis=1)
 tab={}
 for k in sorted(set(count)):
  q=x[u[count==k,::len(ops)//k]]
  if k>1:
   v=(q[:,1:]-q[:,0:1])/n;ok=np.linalg.norm((v-np.rint(v))@c.matrix.T,axis=2).min(1)>1.2;q=q[ok]
  if len(q):tab[int(k)]=q
 return tab
def decompose(n,keys,limit=3):
 if n==0:return [()]
 options=[]
 for k in sorted(keys,reverse=True):
  if k>n:continue
  for d in decompose(n-k,[t for t in keys if t<=k],limit):
   options.append((k,)+d)
   if len(options)==limit:return options
 return options
def select_work(r,c,limit=2200):
 if len(r)<=limit:return r
 q=c.stol_sq(r.hkl)
 ii=np.argsort(q)
 return r.subset(ii[:limit])
def coarse(c,sg,meta,r,T,a,n=36,width=12,depth=1,variant=0):
 ops=list(sg.operations());counts=meta['counts'];tab=mesh(c,ops,n)
 heavy=sorted([e for e in counts if Z(e)>10],key=Z,reverse=True) or [max(counts,key=Z)]
 e=heavy[0]
 decomps=decompose(counts[e],tab.keys(),6)
 seq=decomps[min(variant,len(decomps)-1)]
 print('seed',e,seq,'grid',n,'width',width,flush=True)
 top=min(380,len(r))
 ix=np.argsort(c.stol_sq(r.hkl))[:top];h=r.hkl[ix];y=r.intensity[ix];hh=np.vstack([h,h@T.T])
 q=c.stol_sq(h);f={el:atomic_form_factor(el,q)*np.exp(-8*np.pi**2*.025*q) for el in counts}
 power=sum(counts[t]*v**2 for t,v in f.items())
 w=1/np.maximum(power,.08*power.max())**2
 lookup=np.exp(2j*np.pi*np.arange(n)/n);beam=[(0.,[],np.empty((0,3)),np.zeros(2*len(h),complex))]
 for k in seq[:depth]:
  X=tab[k];power=power-k*f[e]**2
  pool=[]
  for off in range(0,len(X),550):
   Y=X[off:off+550]
   ph=sum(lookup[(Y[:,j]@hh.T)%n] for j in range(k))*np.tile(f[e],2)
   for _,nodes,xyz,F in beam:
    A,B=np.split(abs(F+ph)**2,2,axis=1);A+=power;B+=power
    pred=(1-a)*A+a*B
    dot=pred@(w*y)
    score=1-dot**2/np.maximum(1e-9,(pred**2@w)*(w@y**2))
    for v in np.argsort(score)[:36]:
     x=Y[v]/n;dv=x[0]-xyz
     if len(dv) and np.min(np.linalg.norm((dv-np.rint(dv))@c.matrix.T,axis=1))<1.55:continue
     pool.append((score[v],nodes+[(e,x[0])],np.vstack([xyz,x]),F+ph[v]))
  seen=set();beam=[]
  for t in sorted(pool,key=lambda v:v[0]):
   z=round(t[0],9)
   if z in seen:continue
   beam.append(t);seen.add(z)
   if len(beam)>=width:break
 short=select_work(r,c,1350);out=[]
 for score,nodes,_,_ in beam:
  m=Structure(c,[Atom(t+str(j+1),t,x,u_iso=.025) for j,(t,x) in enumerate(nodes)],sg.xhm(),meta['wavelength'])
  try:
   m,al,sc=fit(m,short,T,a,12,mode='grow')
   v=metric_from(amps(m,short.hkl,T,al),short.intensity)['L2']
   out.append((v,m,al))
  except Exception:traceback.print_exc()
 out.sort(key=lambda v:v[0])
 print('seed work',[(round(t[0],4),round(t[2],3)) for t in out[:5]],flush=True)
 return out
def orbit(x,ops):
 p=np.array([o.apply_to_xyz(x) for o in ops])%1;d=p[:,None]-p[None];d-=np.rint(d)
 return p[~np.tril(np.max(abs(d),axis=2)<1.e-8,-1).any(1)]
def snap(x,ops,mat,tol=.5):
 p=np.array([o.apply_to_xyz(x) for o in ops]);d=p-x;d-=np.rint(d)
 return (x+d[np.linalg.norm(d@mat.T,axis=1)<tol].mean(0))%1
def peaks(rho,limit=2500):
 shape=np.array(rho.shape)
 pts=np.argwhere(maximum_filter(rho,3,mode='wrap')==rho)
 v=rho[tuple(pts.T)];ids=np.argsort(-v)[:limit];x=pts[ids];val=v[ids];loc=x.astype(float)
 for j,t in enumerate(np.eye(3,dtype=int)):
  a=rho[tuple(((x-t)%shape).T)];b=rho[tuple(((x+t)%shape).T)]
  loc[:,j]+=(b-a)/np.maximum(2*(2*val-a-b),1e-10)
 return loc/shape,val
def map_peaks(m,r,T,al,style=0):
 c=m.cell;h=r.hkl;hh=np.vstack([h,h@T.T]);F=structure_factors(m,hh)
 f1,f2=np.split(F,2);fc=np.sqrt((1-al)*abs(f1)**2+al*abs(f2)**2)
 fo=np.sqrt(np.maximum(r.intensity,0));sc=(fo@fc)/(fc@fc)
 ratio=(fo/sc)/np.maximum(fc,.012*np.mean(fc))
 u=np.clip(ratio-1,-1,5)
 if style==1:u*=np.exp(-1.8*c.stol_sq(h))
 if style==2:u=(np.clip(ratio,.0,3)**2-1)/2
 Wt=np.r_[u*(1-al),u*al]*F
 grid=np.ceil(np.array([c.a,c.b,c.c])/.235/12).astype(int)*12
 U=np.zeros(tuple(grid),complex)
 for op in m.operations:
  h1=hh@(np.asarray(op.rot)//op.DEN);phase=np.exp(-2j*np.pi*hh@np.asarray(op.tran)/op.DEN)
  np.add.at(U,tuple((h1%grid).T),Wt*phase)
 return peaks(fft.fftn(U,workers=1).real)
def add(m,counts,pts,limit=6,skip=0,minsep=1.035,sp=True):
 mat=m.cell.matrix;ops=m.operations;nop=len(ops)
 present=[orbit(a.frac,ops) for a in m.atoms];xyz=np.vstack(present) if present else np.empty((0,3))
 left=Counter(counts)
 for a,X in zip(m.atoms,present):left[a.element]-=len(X)
 assert all(z>=0 for z in left.values())
 if not sum(left.values()):return 0
 take=0
 for x in pts:
  dv=xyz-x;dv-=np.rint(dv)
  if len(dv) and np.min(np.linalg.norm(dv@mat.T,axis=1))<minsep:continue
  y=snap(x,ops,mat);orb=orbit(y,ops);k=len(orb)
  if k>1:
   v=orb[1:]-orb[0];v-=np.rint(v)
   if np.min(np.linalg.norm(v@mat.T,axis=1))<minsep:continue
  es=[e for e in left if left[e]>=k and (k==nop or left[e]%nop or (sp and Z(e)>10))]
  if not es:continue
  if skip>0:skip-=1;continue
  if k<nop:
   e=max(es,key=lambda e:((left[e]-k)%nop==0,Z(e)))
  else:e=max(es,key=Z)
  m.atoms.append(Atom(e+str(len(m.atoms)+1),e,y,u_iso=.026));take+=1;left[e]-=k;xyz=np.vstack([xyz,orb])
  if take>=limit or not sum(left.values()):break
 return take
def grow(m,r,T,al,counts,style=0):
 c=m.cell;short=select_work(r,c,2700);last=0
 for it in range(40):
  if inventory(m)==counts:return m,al
  pts,v=map_peaks(m,r,T,al,style=style)
  size=min(10,max(2,len(m.atoms)//2+1)) if style!=1 else 5
  if not add(m,counts,pts,size,sp=style!=1):break
  m,al,_=fit(m,short,T,al,9,mode='grow')
 return m,al
def recycle(m,r,T,al,counts,steps=5,style=0):
 # Remove unstable sites and let a new mixed-domain work map refill them.
 kept=[];p=copy.deepcopy(m)
 for it in range(steps+1):
  p,al,_=fit(p,r,T,al,14,mode='full')
  if inventory(p)!=counts:break
  w=metric_from(amps(p,r.hkl,T,al),r.intensity)['L2']
  kept.append((w,copy.deepcopy(p),al))
  if it==steps:break
  if it:
   n=max(1,min(9,len(p.atoms)//5+1,steps+3-it))
   ids=sorted([i for i,x in enumerate(p.atoms) if x.u_iso>.083 or (x.u_iso>.065 and Z(x.element)<11)],key=lambda j:-p.atoms[j].u_iso)[:n]
   if not ids and w>.165:ids=sorted([i for i,x in enumerate(p.atoms) if Z(x.element)<11],key=lambda j:-p.atoms[j].u_iso)[:n]
   if not ids:break
   p.atoms=[x for j,x in enumerate(p.atoms) if j not in ids];number(p)
   pts,v=map_peaks(p,r,T,al,style=(style+it)%3)
   add(p,counts,pts,n+5,sp=True)
   if inventory(p)!=counts:break
  p=resort(p)
 return min(kept,key=lambda x:x[0])
def save(d,tag,m,r,s,T,al):
 scores=metrics(m,r,s,T,al)
 write_structure(m,d/(tag+'.json'));dump(d/(tag+'.metrics'),dict(tag=tag,**scores))
 print(tag,'sites',scores['sites'],'work/sel',round(scores['work'],4),round(scores['sel'],4),'alpha',round(al,4),'Uhigh',scores['U_high'],flush=True)
 return scores
def run(k,variant=0,depth=1,n=36,keep=4):
 j,meta,c,sg,r,s,a,T=order(k)
 d=j/'models';d.mkdir(exist_ok=True);counts=meta['counts']
 name='o%d_%d_%d_'%(n,variant,depth)
 seeds=coarse(c,sg,meta,r,T,a['minor'],n=n,depth=depth,variant=variant)
 seen=set();rank=0
 for l,m,al in seeds:
  w=round(l,5)
  if w in seen:continue
  seen.add(w)
  tag=name+str(rank);rank+=1
  if (d/(tag+'.metrics')).exists():continue
  try:
   print('grow',tag,flush=True)
   if al<.025 or al>.975:al=a['minor']
   m,al=grow(m,r,T,al,counts,style=(rank-1)%2)
   if inventory(m)!=counts:
    print('incomplete',tag,inventory(m),flush=True);continue
   v,m,al=recycle(m,r,T,al,counts)
   res=save(d,tag,m,r,s,T,al)
   if res['work']<.125 and not res['U_high'] and rank>=2:break
  except Exception:traceback.print_exc()
  if rank>=keep:break
if __name__=='__main__':run(sys.argv[1],*map(int,sys.argv[2:]))
