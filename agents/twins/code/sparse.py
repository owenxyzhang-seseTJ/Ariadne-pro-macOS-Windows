"""Independent normalized-amplitude starts under the agent's trial mixture.
Flat P1 phases are only proposals. Known symmetry, composition and signed intensities govern fitting.
"""
from freephase import *
from review import geom
class Sparse(Free):
 def __init__(self,k,oversample=1.25):
  super().__init__(k,oversample)
  self.new=json.loads((self.j/'decision.json').read_text())
  ix=self.ix
  self.conj=np.ravel_multi_index(tuple((-np.array(np.unravel_index(ix,self.shape)))%self.shape[:,None]),self.shape)
  self.sign=np.where(ix<self.conj,1j,-1j).astype(np.complex64)
 def phase(self,z,steps=500):
  rng=np.random.default_rng(881323+z)
  guess=self.new['minor'];p=self.pair
  al=float(np.clip(guess+rng.choice([0.,0.,-.035,-.09,.03,-.06,-.13,.06]),.05,.485))
  delta=1.-2*al
  noise=(self.r.sigma**2+self.r.sigma[p]**2)/np.maximum(self.exp**2,1.e-9)
  im=.5*(self.y+self.y[p]);dif=.5*(self.y-self.y[p])
  y0=im+dif*delta/(delta**2+np.minimum(.05,noise*rng.choice([.0,.004,.02,.12])))
  env=self.exp
  E=np.sqrt(np.clip(y0/env,0,36.)).astype(np.float32)
  E*=np.exp(-rng.choice([-.55,0.,.4,.85,1.4])*self.q).astype(np.float32)
  E[self.absent]=0.
  inds=self.ix;target=E[self.orig];weak=target<np.quantile(target,[.15,.25,.32,.19][z%4])
  x=rng.normal(size=self.shape).astype(np.float32)
  if z%4==0:
   D=np.zeros(self.shape,np.complex64);D.ravel()[inds]=target**2
   pat=fft.fftn(D).real
   pk,_=peaks(pat,32);pt=np.rint(pk[1+z%16]*self.shape).astype(int)
   x=np.minimum(pat,np.roll(pat,pt,(0,1,2)))+pat.std()*.07*x
  D=fft.ifftn(x)
  F=np.zeros_like(D)
  w=D.ravel()[inds];F.ravel()[inds]=target*w/np.maximum(abs(w),1.e-10)
  thr=rng.uniform(.94,1.4);band=self.band;sign=self.sign
  mode=z%5;relax=[1.,.90,.7,1.,1.][mode]
  n=np.prod(self.shape)
  for it in range(steps):
   rho=fft.fftn(F,workers=1).real;sd=rho.std()
   if it<steps-25:
    # Superflip-like support inversion; soften weak amplitudes while preserving Hermitian symmetry.
    v=np.where(rho<thr*sd,(-.98 if mode<3 else -.85)*rho,rho)
   else:v=np.maximum(rho-.85*sd,0)
   F=fft.ifftn(v,workers=1);F[~band]=0.;F.flat[0]=0.
   w=F.ravel()[inds];amp=abs(w)
   u=target*w/np.maximum(amp,1.e-12)
   if it<steps-35:
    if mode in (0,1,3):u[weak]=sign[weak]*w[weak]
    if mode==2:u[weak]=w[weak]*.85
    if mode==4:u[weak]=sign[weak]*u[weak]
    if relax<1:F*=relax
   F.ravel()[inds]=u
  cc=np.corrcoef(amp,target)[0,1]
  rho,cs=self.correct(rho)
  return float(cc),rho,al,cs
 def seek(self,num,start,steps):
  counts=self.meta['counts'];r=self.r;T=self.T;d=self.j/'models'
  trial=self.new['minor'];sub=select_work(r,self.c,2200);pool=[]
  for z in range(start,start+num):
   cc,rho,aa,cs=self.phase(z,steps)
   m=Structure(self.c,[],self.sg.xhm(),self.meta['wavelength'])
   pts,v=peaks(rho);add(m,counts,pts,limit=180,minsep=1.06,sp=False)
   if inventory(m)!=counts:continue
   fc=amps(m,sub.hkl,T,trial);err=metric_from(fc,sub.intensity)['L2']
   print(z,'cc',round(cc,4),'err',round(err,4),'alpha',round(aa,3),'sym',round(cs,3),flush=True)
   pool.append((err,z,m,aa));pool.sort(key=lambda u:u[0]);pool=pool[:6]
   if err<.30:break
  found=[]
  for err,z,m,aa in pool:
   try:
    write_structure(m,d/('seed'+str(z)+'.json'))
    m,al,_=fit(m,sub,T,aa,14,mode='grow')
    l=metric_from(amps(m,sub.hkl,T,al),sub.intensity)['L2']
    print('initial',z,round(l,4),geom(m),flush=True)
    if l>.415 or (l>.33 and not self.cent):continue
    if l>.24:v,m,al=recycle(m,sub,T,al,counts,steps=7)
    v,m,al=recycle(m,r,T,al,counts,steps=7)
    res=save(d,'f'+str(z),m,r,self.s,T,al)
    if res['work']<.14 and not res['U_high']:break
   except Exception:traceback.print_exc()
if __name__=='__main__':
 k=sys.argv[1];n,start,steps=map(int,sys.argv[2:5])
 Sparse(k,float(sys.argv[5]) if len(sys.argv)>5 else 1.25).seek(n,start,steps)
