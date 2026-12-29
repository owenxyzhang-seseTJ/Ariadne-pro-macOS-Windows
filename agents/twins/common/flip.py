"""Free-origin charge flipping with a floating origin amplitude, measured weak spots and missing-datum relaxation."""
from atomic import *
class Flip(Atomic):
 def phase(self,z,steps=780):
  rng=np.random.default_rng(121068+z);guess=self.new['minor'];p=self.pair
  al=float(np.clip(guess+rng.choice([0.,.015,.03,.05,.065,.09,-.04]),.08,.462))
  delta=1.-2*al;noise=(self.r.sigma**2+self.r.sigma[p]**2)/np.maximum(self.exp**2,1.e-9)
  y0=.5*(self.y+self.y[p])+.5*(self.y-self.y[p])*delta/(delta**2+np.minimum(.15,noise*rng.choice([0.,.1,.7,.035])))
  # Compensate for form factors using either a Wilson curve or an empirical shell mean.
  q=self.q
  if z%2:
   curve=atomic_form_factor('C',q)*np.exp(-2.*q);curve*=np.sqrt(self.y.mean()/np.mean(curve**2));env=curve**2
  else:env=self.exp
  E=np.sqrt(np.clip(y0/env,.0001,18.)).astype(np.float32);E[self.absent]=0.
  idx=self.idx;t=E[self.sidx]
  blur=float(rng.choice([.2,.7,1.2,2.,2.4,3.4,4.5]));t*=np.exp(-blur*q[self.sidx]).astype(np.float32)
  t*=self.sz/np.sqrt(2.*(t@t))
  mode=z%5;weak=t<np.quantile(t,rng.uniform(.11,.28))
  force=(z//5)%4==0
  x=rng.normal(size=self.sh).astype(np.float32)
  if force:x+=x.ravel()[self.SG].reshape(self.sh)
  rot=self.SG
  # Select consistent rotations for Friedel mates on the self-conjugate section.
  ii=self.ix[np.unravel_index(self.ix,self.sh)[2]<self.realshape[-1]]
  hh=np.array(np.unravel_index(ii,self.sh)).T;hh=np.where(hh>self.shape/2,hh-self.shape,hh)
  sgn=np.where(hh@np.array([1,10000,100])<0,-1j,1j).astype('F')
  if force:sgn=np.where(hh[:,1]==0,-1,sgn)
  F=rfftn(x);u=F.ravel()[idx];F.fill(0.);F.ravel()[idx]=t*u/np.maximum(abs(u),1.e-12)
  visible=np.zeros(self.realshape,bool);visible.ravel()[idx]=True;visible.flat[0]=True
  avail=np.flatnonzero((self.band[:,:,:self.realshape[-1]]&~visible).ravel())
  relax=[.0,.58,.85,.99,.92][mode]
  threshold=rng.uniform(.89,1.35);best=-1.;top=None
  for it in range(steps):
   rho=irfftn(F,s=self.sh,workers=1)
   if force:rho=(rho+rho.ravel()[rot].reshape(self.sh))*.5
   if it<12:cut=threshold*rho.std()
   out=np.where(rho<cut,-rho,rho)
   G=rfftn(out,workers=1);v=G.ravel();w=v[idx]
   amp=abs(w)
   if it%16==15:
    cc=np.corrcoef(amp,t)[0,1]
    if cc>best:best=cc;top=F.copy()
    if cc>.85:break
   u=t*w/np.maximum(amp,1.e-10)
   if mode!=4:u[weak]=sgn[weak]*w[weak]
   if relax:F.ravel()[avail]=v[avail]*relax
   F.ravel()[idx]=u;F.flat[0]=v[0]
  F=top
  for it in range(20):
   rho=irfftn(F,s=self.sh,workers=1)
   if force:rho=(rho+rho.ravel()[rot].reshape(self.sh))*.5
   x=np.maximum(rho-(1.18 if it%2 else 1.55)*rho.std(),0.)
   G=rfftn(x,workers=1);w=G.ravel()[idx];amp=abs(w)
   F.ravel()[avail]=G.ravel()[avail]*.94
   F.ravel()[idx]=t*w/np.maximum(amp,1.e-12);F.flat[0]=G.flat[0]
  if not force:rho,cs=self.correct(rho)
  else:cs=1.
  return float(best),rho,al,cs
if __name__=='__main__':
 k=sys.argv[1];n,start,steps=map(int,sys.argv[2:5]);Flip(k,float(sys.argv[5])).seek(n,start,steps)
