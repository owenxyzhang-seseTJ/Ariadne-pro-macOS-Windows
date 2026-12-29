"""Symmetry-constrained dual-space multistart. Seed amplitudes only, then direct mixture fits."""
from orbit import *
class Dual:
 def __init__(self,k,oversample=1.16):
  self.j,self.meta,c,sg,self.r,self.s,a,T=order(k);self.c=c;self.sg=sg;self.a=a;self.T=T
  r=self.r;ops=list(sg.operations());h=r.hkl
  self.cent=sg.is_centrosymmetric()
  rots=np.stack([np.array(o.rot)//o.DEN for o in ops]);trans=np.array([np.array(o.tran)/o.DEN for o in ops])
  self.y=r.intensity
  rt=np.unique(np.r_[rots,-rots],axis=0)
  lookup={tuple(x):i for i,x in enumerate(h)}
  m=h@T.T@rt;canon=m[(m@np.array([1000000,1000,1])).argmin(0),np.arange(len(h))]
  self.pair=np.array([lookup.get(tuple(x),i) for i,x in enumerate(canon)])
  lim=np.max(abs(h@rots),axis=(0,1));dmin=c.d_spacing(h).min()
  shape=np.maximum(np.ceil(np.array([c.a,c.b,c.c])*2/dmin*oversample).astype(int),2*lim+1)
  div=6 if sg.number>142 else 2
  def smooth(n):return next(i for i in range(n,n+200) if i%div==0 and fft.next_fast_len(i,real=True)==i)
  shape=np.array([smooth(t) for t in shape])
  if sg.number>142:shape[:2]=max(shape[:2])
  self.shape=shape
  self.ind=np.ravel_multi_index(tuple(((h@rots)%shape).transpose(2,1,0)),shape)
  phase=np.exp(-2j*np.pi*h@trans.T).astype(np.complex64)
  self.ph=phase.real.copy() if self.cent else phase
  self.absent=np.array([sg.operations().is_systematically_absent(hh.tolist()) for hh in h])
  self.q=c.stol_sq(h);self.exp=np.zeros(len(h))
  for ix in np.array_split(np.argsort(self.q),max(8,len(h)//145)):
   self.exp[ix]=max(.002*np.mean(self.y),self.y[ix].mean())
 def one(self,seed,alpha,iters=180,mode=0):
  rng=np.random.default_rng(seed)
  y=self.y;pair=self.pair;n=len(y)
  y0=(y+y[pair])*.5+(y-y[pair])*.5/max(1-2*alpha,.048)
  E=np.sqrt(np.clip(y0/self.exp,0,24)).astype(np.float32);E[self.absent]=0.
  if self.cent:
   fp=E*rng.choice([-1.,1.],n).astype(np.float32)
  else:fp=E*np.exp(2j*np.pi*rng.random(n)).astype(np.complex64)
  D=np.zeros(self.shape,np.float32 if self.cent else np.complex64);ip=self.ind[:,0];ix=self.ind
  thr=(1.04,1.15,.93,1.22)[seed%4]
  for it in range(iters):
   D.ravel()[ix]=fp[:,None]*self.ph
   rho=fft.fftn(D,workers=1).real
   z=rho.std()
   if it<iters-23:
    out=np.where(rho<thr*z,(-.88 if mode==0 else -.99)*rho,rho)
   else:out=np.maximum(rho-.8*z,0.)
   G=fft.ifftn(out,workers=1).ravel()
   fl=G[ip]
   if self.cent:fl=fl.real
   amp=np.abs(fl)
   target=E
   if mode==2 and it>15:
    base=np.sqrt((1-alpha)*amp**2+alpha*amp[pair]**2)
    target=np.sqrt(np.clip(y/self.exp,0,20))*np.clip(amp/np.maximum(base,.01),0,2)
    target[self.absent]=0.
   fp=target*np.sign(fl) if self.cent else target*fl/np.maximum(amp,1e-6)
   if it<iters-28:
    if mode==0:fp[E<.30]*=-1
    elif mode==1:fp[E<.42]*=-1
  score=np.corrcoef(np.abs(fl),E)[0,1]
  return float(score),rho
 def generate(self,num=10,iters=165,start=0):
  a=self.a;k=a['case'];al=a['minor'];arr=[];d=self.j/'models';d.mkdir(exist_ok=True)
  trial=[al,.75*al,min(.45,al*1.08),.55*al,.20,.35,.41,.15,.46,.28]
  for z in range(start,start+num):
   aa=trial[z%len(trial)]
   score,rho=self.one(53177+z,aa,iters,2 if z%5==2 else (z%2))
   tag='d'+str(z);print('dual',tag,round(aa,4),round(score,4),flush=True)
   arr.append((score,tag,rho.copy(),aa))
   arr.sort(reverse=True,key=lambda t:t[0]);arr=arr[:5]
  for i,(score,tag,rho,aa) in enumerate(arr):
   try:
    m=Structure(self.c,[],self.sg.xhm(),self.meta['wavelength'])
    pts,v=peaks(rho)
    add(m,self.meta['counts'],pts,limit=180,minsep=1.02)
    if inventory(m)!=self.meta['counts']:
     print('incomplete map',tag,inventory(m),flush=True);continue
    sub=select_work(self.r,self.c,3000)
    m,al1,_=fit(m,sub,self.T,al,11,mode='grow')
    value,m,al1=recycle(m,self.r,self.T,al1,self.meta['counts'],steps=4)
    result=save(d,tag,m,self.r,self.s,self.T,al1)
    if result['work']<.13 and not result['U_high'] and i>=1:break
   except Exception:traceback.print_exc()
if __name__=='__main__':Dual(sys.argv[1]).generate(*map(int,sys.argv[2:]))
