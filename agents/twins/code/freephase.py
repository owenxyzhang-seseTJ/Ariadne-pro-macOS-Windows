"""Origin-free variant of phase restart using symmetry-expanded work amplitudes only."""
from restart import *
from ariadne_xtal.hybrid_phasing import resolution_band
class Free(Restart):
 def __init__(self,k,oversample=1.15):
  super().__init__(k,oversample)
  self.band=resolution_band(self.c,tuple(self.shape),float(self.q.max()))
  self.ix=np.r_[self.ii,self.negative]
  _,keep=np.unique(self.ix,return_index=True)
  self.ix=self.ix[keep];self.orig=np.tile(self.source,2)[keep]
  self.density=np.indices(self.shape).reshape(3,-1).T
  self.rot=[]
  for o in self.sg.operations():
   M=(self.density/self.shape@np.array(o.rot).T+np.array(o.tran))/o.DEN
   self.rot.append(np.ravel_multi_index(tuple((np.rint(M*self.shape).astype(int)%self.shape).T),self.shape))
 def correct(self,rho):
  C=fft.fftn(rho,workers=1)
  if self.cent:conv=fft.ifftn(C*C,workers=1).real
  else:
   base=rho.ravel()[self.rot[1]].reshape(self.shape)
   conv=fft.ifftn(C*fft.fftn(base,workers=1).conj(),workers=1).real
  v,cc=peaks(conv,1)
  o=v[0]/2
  if not self.cent:o[1]=0
  from scipy.ndimage import fourier_shift
  y=fft.ifftn(fourier_shift(C,-o*self.shape),workers=1).real.ravel()
  av=sum(y[t] for t in self.rot)/len(self.rot)
  return av.reshape(self.shape),float(cc[0]/(rho**2).sum())
 def phase(self,z,steps=300):
  rng=np.random.default_rng(150781+z)
  guess=self.a['minor'];n=len(self.y);p=self.pair
  al=[guess,guess*.7,.18,.27,.12,.36,.24,.33,.43,.05,.20,.30][z%12]
  delta=max(1.-2*al,.04)
  noise=(self.r.sigma**2+self.r.sigma[p]**2)/np.maximum(self.exp**2,1.e-9)
  im=.5*(self.y+self.y[p]);dif=.5*(self.y-self.y[p])
  y0=im+dif*delta/(delta**2+np.minimum(.08,noise*.05))
  E=np.sqrt(np.clip(y0/self.exp,0,42.)).astype(np.float32)
  E*=np.exp(-(.50 if z%3 else .2)*self.q).astype(np.float32);E[self.absent]=0.
  inds=self.ix;target=E[self.orig];weak=target<.31
  x=rng.normal(size=self.shape).astype(np.float32)
  if z%3==2:
   D=np.zeros(self.shape,np.complex64);D.ravel()[inds]=target**2
   pat=fft.fftn(D).real
   pk,_=peaks(pat,24)
   pt=np.rint(pk[1+z%12]*self.shape).astype(int)
   x=np.minimum(pat,np.roll(pat,pt,(0,1,2)))+pat.std()*.05*x
  D=fft.ifftn(x)
  F=np.zeros_like(D)
  w=D.ravel()[inds];F.ravel()[inds]=target*w/np.maximum(abs(w),1.e-10)
  thr=[1.06,1.20,.95,1.12,1.32][z%5];band=self.band
  for it in range(steps):
   rho=fft.fftn(F,workers=1).real;sd=rho.std()
   if it<steps-24:
    v=np.where(rho<thr*sd,-rho,rho)
   else:v=np.maximum(rho-1.0*sd,0)
   F=fft.ifftn(v,workers=1);F[~band]=0.;F.flat[0]=0.
   w=F.ravel()[inds];amp=abs(w)
   u=target*w/np.maximum(amp,1.e-14)
   if it<steps-32 and z%4!=3:
    u[weak]=1j*w[weak]*np.sign(((inds[weak]*271)%269)-134)
   F.ravel()[inds]=u
  cc=np.corrcoef(amp,target)[0,1]
  rho,cs=self.correct(rho)
  return float(cc),rho,al
if __name__=='__main__':Free(sys.argv[1]).build(*map(int,sys.argv[2:]))
