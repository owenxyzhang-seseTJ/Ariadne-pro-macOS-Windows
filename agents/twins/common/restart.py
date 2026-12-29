"""Dual-space phasing with regularized pair differences and missing-amplitude updates."""
from dual import *
class Restart(Dual):
 def __init__(self,k,oversample=1.27):
  super().__init__(k,oversample)
  self.ii=self.ind.ravel()
  sel=np.unique(self.ii,return_index=True)[1]
  self.source=sel//self.ind.shape[1]
  self.sgphase=self.ph.ravel()[sel]
  self.ii=self.ii[sel]
  self.negative=np.ravel_multi_index(tuple((-np.array(np.unravel_index(self.ii,self.shape)))%self.shape[:,None]),self.shape)
  self.first=self.ind[:,0];self.dd=np.prod(self.shape)
 def phase(self,z,steps=300):
  rng=np.random.default_rng(44091+z)
  guess=self.a['minor'];n=len(self.y);p=self.pair
  al=[guess,guess*.7,.18,.27,.12,.36,.24,.33,.43,.05,.20,.30][z%12]
  delta=max(1.-2*al,.05)
  noise=(self.r.sigma**2+self.r.sigma[p]**2)/np.maximum(self.exp**2,1.e-9)
  im=.5*(self.y+self.y[p]);dif=.5*(self.y-self.y[p])
  y0=im+dif*delta/(delta**2+np.minimum(.12,noise*.15))
  E=np.sqrt(np.clip(y0/self.exp,0,35.)).astype(np.float32)
  E*=np.exp(-(.3 if z%3 else .85)*self.q).astype(np.float32)
  E[self.absent]=0.
  if self.cent:fp=E*rng.choice([-1.,1.],n).astype(np.float32)
  else:fp=E*np.exp(2j*np.pi*rng.random(n)).astype(np.complex64)
  def fill(D,fp):
   y=fp[self.source]*self.sgphase;D.ravel()[self.ii]=y
   if not self.cent:D.ravel()[self.negative]=y.conj()
  D=np.zeros(self.shape,np.float32 if self.cent else np.complex64)
  fill(D,fp)
  x=fft.fftn(D,workers=1).real
  base=x.std();x=x/base
  E=E/base
  # Relaxed reflect-reflect, followed by error reduction and peak sharpening.
  beta=[.72,.88,.94,.80][(z//3)%4];thr=[2.1,1.65,2.55,1.95,2.8,2.25,2.05][z%7]
  mode=z%3
  def up(v,relax):
   H=fft.ifftn(v,workers=1)
   if self.cent:H=H.real.copy()
   w=H.ravel()[self.first].copy();amp=abs(w)
   ph=np.sign(w) if self.cent else w/(amp+1.e-18)
   if relax>0:H*=relax;H.flat[0]=0.
   else:H.fill(0)
   fill(H,E*ph)
   return fft.fftn(H,workers=1).real,amp
  for it in range(steps):
   if it%10==0:sd=x.std()
   cut=thr*sd
   v=np.where(x>cut,x,0.)
   if mode==0:
    f,am=up(2*v-x,.94)
    x+=beta*(f-v)
   elif mode==1:
    f,am=up(2*v-x,.82)
    x=beta*(x-v)+(1-beta)*v+beta*f
   else:
    f,am=up(x,.80)
    x=np.where(f>cut,f,x-beta*f)
   if it%40==39 or it==steps-1:
    if mode!=2:x,_=up(x,.25)
  for t in range(14):
   y=np.maximum(x-(1.45 if t%2==0 else 1.10)*x.std(),0)
   x,am=up(y,.75)
  cc=np.corrcoef(am,E)[0,1]
  return float(cc),x,al
 def build(self,num=24,start=0,steps=260):
  k=self.a['case'];r=self.r;T=self.T;al=self.a['minor'];counts=self.meta['counts'];d=self.j/'models';d.mkdir(exist_ok=True)
  trials=[];sub=select_work(r,self.c,1800)
  for z in range(start,start+num):
   cc,rho,aa=self.phase(z,steps)
   m=Structure(self.c,[],self.sg.xhm(),self.meta['wavelength'])
   pts,v=peaks(rho)
   add(m,counts,pts,limit=180,minsep=1.05)
   fc=amps(m,sub.hkl,T,al)
   err=metric_from(fc,sub.intensity)['L2']
   print(z,'cc',round(cc,4),'err',round(err,4),'alpha',round(aa,3),len(m.atoms),flush=True)
   if inventory(m)!=counts:continue
   trials.append((err,z,m,aa));trials.sort(key=lambda u:u[0])
   if err<.35 and len(trials)>=5:break
  best=1.
  for err,z,m,aa in trials[:4]:
   try:
    m,a,_=fit(m,sub,T,aa,10,mode='grow')
    l=metric_from(amps(m,sub.hkl,T,a),sub.intensity)['L2']
    if l>.39 and best<l-.055:continue
    best=min(best,l)
    if l>.38:
     v,m,a=recycle(m,sub,T,a,counts,steps=4)
    v,m,a=recycle(m,r,T,a,counts,steps=5 if l<.4 else 2)
    res=save(d,'p'+str(z),m,r,self.s,T,a)
    if res['work']<.125 and not res['U_high']:break
   except Exception:traceback.print_exc()
if __name__=='__main__':Restart(sys.argv[1]).build(*map(int,sys.argv[2:]))
