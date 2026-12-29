"""Twin-pair intensity projection on real density. All candidate generation uses work only."""
from orbit import *
from scipy.fft import rfftn,irfftn
from review import geom
from pathlib import Path
class Joint:
 def __init__(self,k,law,over=1.13):
  self.meta,self.c,self.sg,self.r,self.s=load(k)
  self.law=law;self.k=k;self.T=T=np.array(next(q['T'] for q in self.meta['laws'] if q['id']==law))
  self.ops=ops=list(self.sg.operations());c=self.c
  rot=np.array([np.array(o.rot)//o.DEN for o in ops]);rt=np.unique(np.r_[rot,-rot],axis=0)
  def canon(H):
   x=H@rt
   return x[(x@np.array([1000000,1000,1])).argmin(0),np.arange(len(H))]
  h=self.r.hkl;assert np.array_equal(canon(h),h)
  mate=canon(h@T.T)
  unique=np.unique(np.r_[h,mate],axis=0);ids={tuple(t):i for i,t in enumerate(unique)}
  self.p=p=np.array([ids[tuple(t)] for t in canon(unique@T.T)])
  assert np.array_equal(p[p],np.arange(len(p)))
  ii=np.array([ids[tuple(t)] for t in h]);self.ii=ii
  y=np.zeros(len(p));sig=np.zeros_like(y);seen=np.zeros(len(p),bool);seen[ii]=True
  y[ii]=self.r.intensity;sig[ii]=self.r.sigma
  self.absent=ab=np.array([self.sg.operations().is_systematically_absent(hi.tolist()) for hi in unique]);self.seen=seen
  y[~seen]=y[p[~seen]];sig[~seen]=sig[p[~seen]]
  self.uniq=unique;self.y=y;self.sig=sig
  self.paired=seen&seen[p];self.q=q=.5*(c.stol_sq(unique)+c.stol_sq(unique[p]))
  self.sbar=avg=.5*(y+y[p]);exp=np.zeros_like(y)
  for ix in np.array_split(np.argsort(q),max(8,len(q)//240)):
   exp[ix]=max(.002*np.mean(y),np.mean(avg[ix]))
  self.exp=(exp+exp[p])/2
  self.contrast=(y-y[p])/np.maximum(y+y[p],self.exp*.1)
  self.variance=(sig**2+sig[p]**2)/np.maximum(y+y[p],self.exp*.14)**2
  lim=np.max(abs(unique@rot),axis=(0,1));dmin=np.min(c.d_spacing(unique))
  rough=np.maximum(np.ceil(np.array([c.a,c.b,c.c])*2/dmin*over).astype(int),2*lim+1)
  denom=np.array([o.tran for o in ops]);m=ops[0].DEN
  div=np.lcm.reduce(m//np.gcd(denom,m),axis=0);div=np.lcm(div,2)
  def smooth(n,d):return next(i for i in range(n,n+300) if i%d==0 and fft.next_fast_len(i,real=True)==i)
  shape=np.array([smooth(t,d) for t,d in zip(rough,div)])
  if self.sg.number>74 and any(np.any(np.abs(u)-np.diag(np.diag(abs(u)))) for u in rot):
   shape[:2]=max(shape[:2])
   if self.sg.number>=195:shape[:]=max(shape)
  self.shape=shape;self.sh=tuple(shape);self.half=tuple(shape[:2])+(shape[-1]//2+1,);self.size=np.prod(shape)
  xyz=np.indices(self.sh,dtype=np.int32).reshape(3,-1).T
  self.rev=[]
  for o in ops[1:]:
   shift=(xyz/shape@(np.array(o.rot).T)+np.array(o.tran))*shape/o.DEN
   assert np.max(abs(shift-np.rint(shift)))<1.e-4
   self.rev.append(np.ravel_multi_index(tuple((np.rint(shift).astype(int)%shape).T),shape).astype('i'))
  sym=np.transpose(unique@rt,(1,0,2))%shape
  src=np.broadcast_to(np.arange(len(p))[:,None],sym.shape[:2]);keep=sym[:,:,2]<=shape[2]//2
  ix=np.ravel_multi_index(tuple(sym[keep].T),self.half)
  take,first=np.unique(ix,return_index=True);self.ind=take;self.src=src[keep][first]
  rep=np.empty(len(p),int);rep[self.src]=take;self.rep=rep
  assert len(set(self.src))==len(p)
  self.scale=np.bincount(self.src,weights=np.where(((take%self.half[-1])==0)|((take%self.half[-1])==self.half[-1]-1),1.,2.))
  self.qr=np.fft.fftfreq(shape[0]);self.bs=(ab&ab[p])
  self.data_scale=(c.a*c.b*c.c)/self.size
 def sym(self,x):
  y=x.copy().ravel();v=x.ravel()
  for ix in self.rev:y+=v[ix]
  return y.reshape(self.sh)/(len(self.rev)+1)
 def projection(self,z,alpha,kind='joint'):
  rng=np.random.default_rng(73240+z)
  p=self.p;src=self.src;rep=self.rep;ab=self.absent
  blur=[.9,.3,1.6,2.7,.0,1.2][z%6]
  base=np.clip(self.sbar/self.exp,.00001,36.)*np.exp(-2*blur*self.q)
  base[self.bs]=0
  norm=self.size**2/np.sum(base*self.scale)
  base=(base*norm).astype('f')
  counts=self.meta['counts'];dc=np.sqrt(norm)*sum(v*Z(t) for t,v in counts.items())/np.sqrt(sum(v*Z(t)**2 for t,v in counts.items()))
  aa=alpha
  d=float(1-2*aa)
  var=self.variance
  eta=[.00035,.001,.004,.00003][(z//2)%4]
  lam=np.clip(.5*var+eta,eta,1.0)
  w=d*d/(d*d+lam)
  # At equal fractions the data identify the total, not the split.
  prior=np.where(self.paired,1.-w,1.)
  add=np.where(self.paired,d*self.contrast/(d*d+lam),0.)
  force=ab|ab[p]
  if kind=='independent':prior*=0.
  elif kind=='summed':prior[:]=1.;add[:]=0.
  add=np.clip(add,-.995,.995);add[force]=(ab[p].astype(int)-ab.astype(int))[force];prior[force]=0.
  prior=prior.astype('f');add=add.astype('f')
  av=~(ab|ab[p]);both=self.paired&av;both[self.p==np.arange(len(p))]=False
  inv=np.where(~self.paired&self.seen,1,np.where(~self.paired,-1,0)).astype('f')
  inv[self.bs]=0
  def transform(F,relax):
   flat=F.ravel();values=flat[rep];power=values.real**2+values.imag**2
   sum0=power+power[p]
   ratio=(power-power[p])/np.maximum(sum0,1.e-9)
   split=np.clip(add+prior*ratio,-.9999,.9999)
   split[force]=add[force]
   den=1+d*inv*split
   goal=base*(1+split)/np.maximum(den,.01)
   gain=np.sqrt(np.maximum(0,goal)/np.maximum(power,1.e-12))
   saved=flat[self.ind]*gain[src];avg=flat[0]
   F*=relax;flat[self.ind]=saved;flat[0]=min(max(avg.real,0.),1.50*dc) if z%4 in (1,3) else avg
   return F
  return transform,base
 def phase(self,z,alpha,steps=350,kind='joint'):
  rng=np.random.default_rng(520104+z)
  beta=[.75,.95,.63,.83][z%4];thr=[2.0,1.56,2.42,1.85,1.33,2.32][(z//2)%6]
  relax=[.84,.96,.65,.97,1.,.88][z%6]
  mode=(2 if z>=20 and z%3 else z%4);project,amp=self.projection(z,alpha,kind)
  x=self.sym(rng.standard_normal(self.sh,dtype=np.float32));x/=x.std()
  p=self.p;target=np.sqrt(amp);ok=~self.bs;target0=target[ok];denom=np.linalg.norm(target0)
  angle=self.seen.astype('f')-self.seen[p].astype('f')
  def assess(F):
   if kind=="observed":return self.observed_error(F)
   y=abs(F.ravel()[self.rep])**2;cur=np.sqrt(.5*((y+y[p])+(1-2*alpha)*angle*(y-y[p])))[ok]
   return float(np.linalg.norm(target0-cur*(target0@cur/max(cur@cur,1.e-20)))/denom)
  def project_real(y):
   return irfftn(project(rfftn(y,workers=1),relax),s=self.sh,workers=1)
  x=project_real(x);best=10;top=None
  for i in range(steps):
   if i and i%30==0:x=self.sym(x)
   if mode in [0,1,2]:
    if i%4==0:
     cut=thr*x.std()
     if mode==2:cut=([1.30,1.50,1.17,1.65,1.93,1.42][(z//2)%6] if z>=20 else 1.30)*x.std()
    if mode==0:obj=np.where(x>=cut,x,0.)
    elif mode==1:obj=np.maximum(x-.78*cut,0.)
    else:obj=np.where(x>=cut,x-.25*cut,0.)
    y=2*obj-x
    m=project_real(y)
    x+=beta*(m-obj)
   else:
    if i<10:cut=.6*thr*x.std()
    obj=np.where(x>=cut,x,0.)
    m=project_real(2*obj-x);x=m
   if i%12==11 or i==steps-1:
    err=assess(rfftn(obj,workers=1))
    if err<best:best=err;top=obj.copy()
    if err<.103 and i>55:break
  y=self.sym(top)
  for j in range(24):
   y=project_real(y)
   y=np.maximum(y-(.84 if j%3==0 else 1.23)*y.std(),0.)
  return best,self.sym(y),assess(rfftn(y,workers=1))
 def estimate(self,rho,alpha):
  m=Structure(self.c,[],self.sg.xhm(),self.meta['wavelength'])
  pts,height=peaks(rho)
  add(m,self.meta['counts'],pts,limit=max(180,sum(self.meta['counts'].values())),minsep=1.04,sp=False)
  if not m.atoms:return 1,m,[],[]
  rr=select_work(self.r,self.c,2300);err=metric_from(amps(m,rr.hkl,self.T,alpha),rr.intensity)['L2']
  return err,m,pts,height
 def search(self,d,start,stop,alpha,steps,kind):
  d.mkdir(exist_ok=True,parents=True);print('grid',self.shape,'pair count',sum(self.paired)//2,'work',len(self.r),flush=True)
  for z in range(start,stop):
   tag=kind+str(z);rec=d/(tag+'.json')
   if (d/(tag+'.stats')).exists():continue
   best,rho,err=self.phase(z,alpha,steps,kind)
   model_err,m,pts,v=self.estimate(rho,alpha)
   if not len(pts) or v[0]<1.e-5:continue
   write_structure(m,rec)
   np.savez_compressed(d/(tag+'.npz'),xyz=pts,heights=v,grid=self.shape)
   out=dict(tag=tag,relative=best,polished=err,low_resolution=model_err,sites=len(m.atoms),complete=inventory(m)==self.meta['counts'],alpha=alpha,law=self.law,top=[round(float(j),2) for j in v[:14]])
   dump(d/(tag+'.stats'),out)
   print(tag,round(best,4),round(err,4),round(model_err,4),len(m.atoms),out['top'][:8],flush=True)
if __name__=='__main__':
 k,law,alpha,kind,start,num,steps,over=sys.argv[1:]
 Joint(k,law,float(over)).search(W/'development'/k/(kind+'_'+over.replace('.','p')),int(start),int(start)+int(num),float(alpha),int(steps),kind)
