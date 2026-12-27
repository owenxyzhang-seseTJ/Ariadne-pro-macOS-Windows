"""Restart phasing with an atomic-density projection and a bounded missing-amplitude estimate."""
from sparse import *
from scipy.fft import rfftn,irfftn
class Atomic(Sparse):
 def __init__(self,k,oversample=1.1):
  super().__init__(k,oversample)
  self.sh=tuple(self.shape);self.sz=np.prod(self.shape)
  self.realshape=self.sh[:2]+(self.sh[-1]//2+1,)
  u=np.array(np.unravel_index(self.ix,self.sh))
  ok=u[2]<self.realshape[-1]
  self.idx=np.ravel_multi_index(tuple(u[:,ok]),self.realshape)
  self.sidx=self.orig[ok]
  self.outer=np.flatnonzero(~self.band[:,:,:self.realshape[-1]].ravel())
  self.inner=np.flatnonzero(self.band[:,:,:self.realshape[-1]].ravel())
  self.natoms=sum(self.meta['counts'].values())
  self.dx=abs(np.linalg.det(self.c.matrix))/self.sz
  self.SG=self.rot[1] if len(self.rot)==2 else None
 def phase(self,z,steps=500):
  rng=np.random.default_rng(7833112+z)
  guess=self.new['minor'];p=self.pair
  al=float(np.clip(guess+rng.choice([0.,0.,-.035,-.07,.04,.02,.06]),.05,.48))
  delta=1.-2*al
  noise=(self.r.sigma**2+self.r.sigma[p]**2)/np.maximum(self.exp**2,1.e-9)
  y0=.5*(self.y+self.y[p])+.5*(self.y-self.y[p])*delta/(delta**2+np.minimum(.1,noise*rng.choice([0,.10,.8,.035])))
  E=np.sqrt(np.clip(y0/self.exp,0,20.)).astype(np.float32)
  bl=rng.choice([.1,.5,1.,1.5,2.5,3.2]);E*=np.exp(-bl*self.q).astype(np.float32)
  E[self.absent]=0.
  idx=self.idx;t=E[self.sidx]
  # Forward and inverse FFTs are conjugate conventions, and leave the density real.
  t=t*(self.sz/np.sqrt(2*(t@t)))
  scale=float(t.mean())
  x=rng.normal(size=self.sh).astype(np.float32)
  mode=z%6;sym=mode!=5 and self.SG is not None
  if sym:x+=x.ravel()[self.SG].reshape(self.sh)
  if z%7==0:
   F=np.zeros(self.realshape,np.complex64);F.ravel()[idx]=t**2
   pat=irfftn(F,s=self.sh);pk,_=peaks(pat,42);pt=np.rint(pk[1+z%25]*self.shape).astype(int)
   y=np.minimum(pat,np.roll(pat,pt,(0,1,2)))
   if sym:y+=y.ravel()[self.SG].reshape(self.sh)
   x=.18*x+y/y.std()
  b=rng.choice([.58,.77,.90,.99,.42]).astype(np.float32)
  # Radius of positive atomic cores in the continuous grid approximation.
  vol=rng.uniform(.13,.63)
  count=int(vol*self.natoms/self.dx)
  relax=rng.choice([.42,.78,.90,.98]).astype(np.float32)
  high=rng.choice([0.,.1,.35,.68]).astype(np.float32)
  def project(y):
   F=rfftn(y,workers=1)
   v=F.ravel();w=v[idx];am=abs(w)
   v*=relax
   v[self.outer]*=high
   v[0]=0.
   v[idx]=t*w/np.maximum(am,1.e-9)
   return irfftn(F,s=self.sh,workers=1),am
  x,_=project(x)
  for it in range(steps):
   if sym and it%8==0:x=(x+x.ravel()[self.SG].reshape(self.sh))*.5
   if it%6==0:
    if mode in [0,2,3,5]:cut=np.partition(x.ravel(),-count)[-count]
    else:cut=(1.45+.9*vol)*x.std()
   if mode==2:a=np.maximum(x-.38*cut,0.)*(x>=cut)
   else:a=np.where(x>cut,x,0.)
   p0,am=project(2*a-x)
   if mode!=3:x+=b*(p0-a)
   else:x=b*(x-a+p0)+(1.-b)*a
   if it%120==119 and z%2==0:x,_=project(a)
  rho,_=project(a)
  for t0 in range(20):
   rho,am=project(np.maximum(rho-(1.5 if t0%2==0 else 1.)*rho.std(),0.))
  cc=np.corrcoef(am,t)[0,1]
  if not sym:rho,cs=self.correct(rho)
  else:cs=float(np.dot(rho.ravel(),rho.ravel()[self.SG])/np.sum(rho**2))
  return float(cc),rho,al,cs
if __name__=='__main__':
 k=sys.argv[1];n,start,steps=map(int,sys.argv[2:5]);Atomic(k,float(sys.argv[5])).seek(n,start,steps)
