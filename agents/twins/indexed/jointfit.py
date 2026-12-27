"""AriadneXL mixed-observation least squares for indexed overlap groups of arbitrary width."""
from ariadne_xtal.refinement import _Parameterization
from physics import *
from mixture import Mixed,simplex,weighted_positive
from review import geom,neighbours
from scipy.sparse import csr_matrix
from scipy import fft
from orbit import peaks,add,orbit
from itertools import product
def amp(m,obs,a):
 y=obs.matrix(a)@(np.abs(structure_factors(m,obs.h))**2)
 return np.sqrt(np.maximum(y,0.))
def summarize(m,r,s,a):
 assert np.all(np.asarray(a)>=0) and abs(sum(a)-1)<1e-7
 wt=metric_from(amp(m,r,a),r.y);st=metric_from(amp(m,s,a),s.y,wt['s_F'])
 return dict(work=wt['L2'],work_R1=wt['R1'],sel=st['L2'],sel_R1=st['R1'],s_F=wt['s_F'],fractions=list(map(float,a)),U_bounds=bounds(m),U_high=sum(float(p.u_iso)>.10 for p in m.atoms),sites=len(m.atoms),**geom(m))
def initialfractions(m,r,a):
 # Warm-start the mixture without choosing between unidentifiable columns.
 power=np.abs(structure_factors(m,r.h))**2;K=r.components(power)
 pred=K@a;sc=max(1.e-9,(r.fo@np.sqrt(pred))/max(1e-8,pred.sum()))**2
 w=1/np.sqrt(r.s**2+(.075*pred*sc)**2+(.065*r.fo.dot(r.fo)/r.n)**2)
 trial=simplex(weighted_positive(K*w[:,None],r.y*w,.0002)/sc,.005)
 v=lambda s:metric_from(np.sqrt(np.maximum(0,K@s)),r.y)['L2']
 return min([a,trial,simplex(trial+a),simplex(3*a+trial)],key=v)
def gauged(a):
 # Orthonormal differences on the simplex. Keep structurally identical columns tied.
 d=len(a);A=np.eye(d)[:,:-1]-np.eye(d)[:,-1:]
 return np.linalg.qr(A,mode='reduced')[0]
def fit_grouped(m,r,a,steps=13,mode='full',fixed=False,refine_pop=True,warm=False):
 m=copy.deepcopy(m);a=np.array(a,dtype=float);a=simplex(a,1.e-5)
 for v in m.atoms:v.refine_xyz=not fixed;v.u_iso=np.clip(v.u_iso,.00031,.1999)
 if warm and refine_pop:a=initialfractions(m,r,a)
 Q=gauged(a)
 opt=RefinementOptions(u_min=.0003,u_max=.20)
 par=_Parameterization(m,opt,1.,np.ones(1),[])
 pred=DiffractionPredictor(par,r.h,block_size=1024,backend='cpp')
 x=np.array(par.start);lo=np.array(par.lower);hi=np.array(par.upper)
 v=np.sqrt(np.maximum(r.matrix(a)@pred.evaluate(x,False)[1],0.))
 x[-1]=np.clip(2*np.log(max(r.fo@v/max(1e-8,v@v),1.e-8)),-29,29)
 mu=.018 if mode!='review' else .004
 ybar=max(1e-7,np.mean(r.fo**2))
 for it in range(steps):
  _,I,J=pred.evaluate(x)
  M=r.matrix(a);f=M@I;A=M@J
  if refine_pop:A=np.column_stack((A,r.components(I)@Q))
  if mode=='review':
   transform=lambda y:np.sqrt(y.clip(1.e-12*ybar))
   A=A/(2*transform(f)[:,None]);target=r.fo
  else:
   frac=.16 if mode=='grow' else .045;floor=.12 if mode=='grow' else .012
   wt=1/np.sqrt(r.s**2+(frac*(np.maximum(r.y,0)+2*f)/3)**2+(floor*ybar)**2)
   transform=lambda y:y*wt
   A=A*wt[:,None];target=r.y*wt
  resid=target-transform(f);loss=float(resid@resid)
  H=A.T@A;rhs=A.T@resid;rg=np.diag(H)+1e-5
  for attempt in range(7):
   step=solve(H+np.diag(mu*rg),rhs,assume_a='pos',check_finite=False)
   dx=step[:len(x)]
   for block in par.blocks:
    kind,ix=block[:2]
    if kind=='xyz':
     norm=np.linalg.norm(m.cell.matrix@block[-1]@dx[ix])
     if norm>.32:dx[ix]*=.32/norm
    if kind=='uiso':dx[ix]=np.clip(dx[ix],-.99,.93)
    if kind=='scale':dx[ix]=np.clip(dx[ix],-.7,.7)
   aa=a.copy()
   if refine_pop:
    da=Q@step[len(x):];aa=simplex(a+da*min(1.,.12/max(1e-8,abs(da).max())),1e-5)
    if r.tied:
     for i,j in r.tied:aa[i-1]=aa[j-1]=.5*(aa[i-1]+aa[j-1])
   xx=np.clip(x+dx,lo,hi)
   _,nextI,_=pred.evaluate(xx,False)
   err=target-transform(r.matrix(aa)@nextI)
   v=float(err@err)
   if v<loss:
    a=aa;x=xx;mu=max(1.e-6,.32*mu);break
   mu*=6.
  else:break
  if (loss-v)<1.e-6*loss:break
 model,_,_=par.unpack(x);pred.validate_site_multiplicities(model)
 for p in model.atoms:p.refine_xyz=True
 return number(model),a
def delta_map(m,r,a,style=0):
 h=r.h;F=structure_factors(m,h)
 M=r.matrix(a);Amp=np.sqrt(np.maximum(M@abs(F)**2,0.))
 scale=max(1.e-10,Amp@r.fo/max(Amp@Amp,1e-9))
 diff=np.clip((r.fo/scale)/np.maximum(Amp,.012*Amp.mean())-1.,-1.,5.)
 if style==1:diff=(np.minimum(3.,diff+1.)**2-1.)/2.
 w=M.T@diff
 norm=(M.T@np.ones(r.n));w/=np.maximum(norm,.5*np.median(norm))
 w[r.absent]=0.
 if style==2:w*=np.exp(-1.6*r.q)
 coeff=w*F;c=m.cell
 shape=np.ceil(np.array([c.a,c.b,c.c])/.235/12).astype(int)*12
 grd=np.zeros(shape,dtype=complex)
 for op in m.operations:
  h1=h@(np.asarray(op.rot)//op.DEN);phase=np.exp(-2j*np.pi*h@np.asarray(op.tran)/op.DEN)
  np.add.at(grd,tuple((h1%shape).T),coeff*phase)
 return peaks(fft.fftn(grd,workers=1).real)
def strength(m,r,a,common=True):
 # Approximate continuous element ranking from derivatives of each site's scattering power.
 n=len(m.atoms);h=r.h;q=r.q
 F=structure_factors(m,h);M=r.matrix(a);pred=np.sqrt(np.maximum(M@abs(F)**2,1e-10))
 sc=(pred@r.fo)/max(1.e-8,pred@pred);G=np.empty((r.n,n));total=np.zeros(r.m,complex)
 for i,t in enumerate(m.atoms):
  val=sum(np.exp(2j*np.pi*(h@p))for p,_ in unique_sites(m,t))
  u=.032 if common else np.clip(t.u_iso,.014,.057)
  cur=atomic_form_factor(t.element,q)*np.exp(-8*np.pi**2*q*u)*val
  G[:,i]=sc*(M@(np.conj(F)*cur).real)/np.maximum(pred,.03*pred.mean())/Z(t.element)
  total+=cur
 target=r.fo-sc*pred+sc*(M@(np.conj(F)*(F-total)).real)/np.maximum(pred,.03*pred.mean())
 A=G.T@G;ridge=.04*np.trace(A)/max(1,n)
 dz=solve(A+ridge*np.eye(n),G.T@target,assume_a='pos')
 return np.array([Z(t.element) for t in m.atoms])+dz
def sortsites(m,r,a,common=True):
 q=copy.deepcopy(m);z=strength(m,r,a,common);mult=mults(m)
 for k in set(mult):
  ids=np.flatnonzero(mult==k);els=sorted([m.atoms[i].element for i in ids],key=Z)
  for i,e in zip(ids[np.argsort(z[ids])],els):
   p=q.atoms[i]
   if e!=p.element:
    p.u_iso=float(np.clip(p.u_iso+np.log(Z(e)/Z(p.element))/11.,.008,.08))
    p.element=e
 return number(q)
def polish_grouped(m,r,s,a,repeat=1):
 assert inventory(m)==r.meta['counts']
 options=[]
 for i in range(repeat+1):
  m,a=fit_grouped(m,r,a,steps=12,mode='full',warm=i==0)
  z=summarize(m,r,s,a);options.append((z['work'],m,a))
  if i!=repeat:m=sortsites(m,r,a,i==0)
 _,m,a=min(options,key=lambda x:x[0])
 m,a=fit_grouped(m,r,a,steps=14,mode='review')
 assert inventory(m)==r.meta['counts']
 return m,a
def fill_subset(m,r,a,counts,cycles=15):
 for ii in range(cycles):
  if inventory(m)==counts:break
  p,h=delta_map(m,r,a,ii%3)
  if not add(m,counts,p,limit=max(4,min(18,1+len(m.atoms)//2)),minsep=1.075,sp=True):break
  m,a=fit_grouped(m,r,a,steps=9,mode='grow' if ii<3 else 'full')
 return m,a
