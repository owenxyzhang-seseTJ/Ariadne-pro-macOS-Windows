"""Origin-free positive-density search with capped latent amplitudes for imperfectly measured molecular twins."""
from sparse import *
class Positive(Sparse):
 def phase(self,z,steps=420):
  rng=np.random.default_rng(78221+z)
  guess=self.new['minor'];p=self.pair
  al=float(np.clip(guess+rng.choice([0.,0.,-.015,-.06,.025,-.03]),.05,.48))
  delta=1.-2*al;noise=(self.r.sigma**2+self.r.sigma[p]**2)/np.maximum(self.exp**2,1.e-9)
  y0=.5*(self.y+self.y[p])+.5*(self.y-self.y[p])*delta/(delta**2+np.minimum(.05,noise*.025))
  env=self.exp
  E=np.sqrt(np.clip(y0/env,0,18.)).astype(np.float32)
  E*=np.exp(-rng.choice([.0,.40,1.0,1.45])*self.q).astype(np.float32)
  E[self.absent]=0.
  inds=self.ix;target=E[self.orig];weak=target<np.quantile(target,[.13,.20,.27,.32][z%4])
  x=rng.normal(size=self.shape).astype(np.float32)
  if z%3==0:
   D=np.zeros(self.shape,np.complex64);D.ravel()[inds]=target**2
   pat=fft.fftn(D).real
   pk,_=peaks(pat,42);pt=np.rint(pk[1+z%25]*self.shape).astype(int)
   x=np.minimum(pat,np.roll(pat,pt,(0,1,2)))+pat.std()*.2*x
  D=fft.ifftn(x);F=np.zeros_like(D)
  w=D.ravel()[inds];F.ravel()[inds]=target*w/np.maximum(abs(w),1.e-10)
  thr=rng.uniform(.93,1.43);band=self.band;sign=self.sign
  mode=z%6
  allhidden=band.copy();allhidden.ravel()[inds]=False;allhidden.flat[0]=False
  hidden=np.where(allhidden.ravel())[0]
  damp=[.5,.8,.88,1.,.75,.95][mode]
  for it in range(steps):
   rho=fft.fftn(F,workers=1).real;sd=rho.std()
   if it<steps-28:
    v=np.where(rho<thr*sd,-rho,rho)
    if mode>2 and (it+1)%27==0:v=np.maximum(rho-1.7*sd,0)
   else:
    v=np.maximum(rho-(1.15 if it%2 else .75)*sd,0.)
   G=fft.ifftn(v,workers=1);G[~band]=0.;G.flat[0]=0.
   w=G.ravel()[inds];amp=abs(w)
   u=target*w/np.maximum(amp,1.e-12)
   if it<steps-32:
    if mode in (0,1,3):u[weak]=sign[weak]*w[weak]
    if mode==2:u[weak]=w[weak]*.85
    if mode==4:u[weak]=sign[weak]*u[weak]
    if mode==5:u[weak]=.3*sign[weak]*u[weak]+.7*w[weak]
   G.ravel()[inds]=u
   gh=G.ravel()[hidden]
   G.ravel()[hidden]=gh*np.minimum(damp,2.45/np.maximum(abs(gh),1.e-8))
   F=G
  cc=np.corrcoef(amp,target)[0,1]
  rho,cs=self.correct(rho)
  return float(cc),rho,al,cs
if __name__=='__main__':
 k=sys.argv[1];n,start,steps=map(int,sys.argv[2:5])
 Positive(k,float(sys.argv[5])).seek(n,start,steps)
