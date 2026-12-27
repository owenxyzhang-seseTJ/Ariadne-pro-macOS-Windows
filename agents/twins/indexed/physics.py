"""Mixed-intensity research adapter for AriadneXL at measured reciprocal indices.
The index-pair forward model uses native structure factors and analytic derivatives at h and T h separately.
"""
import os
os.environ.setdefault('ARIADNE_CPU_THREADS','1')
import numpy as np,gemmi as g,json,copy
from ariadne_xtal import Cell,Atom,Structure,Reflections,structure_factors
from ariadne_xtal.io import write_structure,read_structure
from ariadne_xtal.scattering import atomic_form_factor
from ariadne_xtal.refinement import _Parameterization,RefinementOptions
from ariadne_xtal.derivatives import DiffractionPredictor
from ariadne_xtal.symmetry import unique_sites
from scipy.linalg import solve
from collections import Counter
from screen import W,load
def dump(p,x):
 p.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False,default=lambda t:t.tolist())+'\n')
def Z(e):return g.Element(e).atomic_number
def typed(m):
 return [a.element for a in m.atoms]
def number(m):
 for i,a in enumerate(m.atoms):a.label=a.element+str(i+1)
 return m
def mults(m):
 return np.array([len(unique_sites(m,a)) for a in m.atoms])
def inventory(m):
 result=Counter()
 for a,n in zip(m.atoms,mults(m)):result[a.element]+=int(n)
 return result
def bounds(m):return sum(a.u_iso<.00035 or a.u_iso>.1999 for a in m.atoms)
def amps(m,h,T,al):
 if T is None or al==0:return np.abs(structure_factors(m,h))
 a,b=np.split(structure_factors(m,np.vstack((h,h@T.T))),2)
 return np.sqrt((1-al)*abs(a)**2+al*abs(b)**2)
def metric_from(fc,y,scale=None):
 fo=np.sqrt(np.maximum(y,0))
 if scale is None:scale=float(fc@fo/max(fc@fc,1e-30))
 delta=fo-scale*fc
 return dict(L2=float(np.linalg.norm(delta)/np.linalg.norm(fo)),R1=float(abs(delta).sum()/fo.sum()),s_F=scale)
def metrics(m,r,s,T,al):
 fc=amps(m,np.vstack([r.hkl,s.hkl]),T,al)
 w=metric_from(fc[:len(r)],r.intensity);v=metric_from(fc[len(r):],s.intensity,w['s_F'])
 return dict(work=w['L2'],work_R1=w['R1'],sel=v['L2'],sel_R1=v['R1'],s_F=w['s_F'],alpha=float(al),U_bounds=bounds(m),U_high=sum(a.u_iso>.10 for a in m.atoms),sites=len(m.atoms))
def fit(m,r,T,al,steps=12,mode='full',fixed=False,ref_alpha=True):
 """Diagonally damped Gauss-Newton with ariadne_xtal's symmetry and gauge restrictions.
 Early steps use a variance floor for incomplete models. Review optimizes work amplitude L2.
 """
 m=copy.deepcopy(m)
 early=mode=='grow';amin=.001 if early else .0003;amax=.080 if early else .20
 for a in m.atoms:
  a.u_iso=np.clip(a.u_iso,amin*1.01,amax*.999)
  a.refine_xyz=not fixed
 two=T is not None
 if not two:al=0.
 if two and ref_alpha:al=float(np.clip(al,.01,.99))
 h=r.hkl;hh=np.vstack([h,h@T.T]) if two else h
 n=len(h);y=r.intensity;fo=np.sqrt(y.clip(0));ytwo=max(1e-8,np.mean(fo**2))
 opt=RefinementOptions(u_min=amin,u_max=amax)
 par=_Parameterization(m,opt,1.,np.ones(1),[])
 pred=DiffractionPredictor(par,hh,block_size=1024,backend='cpp')
 x=np.array(par.start)
 lo=np.array(par.lower);hi=np.array(par.upper)
 mix=lambda t,a: (1-a)*t[:n]+a*t[n:] if two else t
 p0=mix(pred.evaluate(x,False)[1],al)
 amp=np.sqrt(p0)
 x[-1]=np.clip(2*np.log(max(amp@fo/max(amp@amp,1e-20),1e-10)),-29,29)
 # A fixed work-reflection weight within each damping cycle.
 damp=.03 if early else .005
 best=None
 for step in range(steps):
  mm,I,J=pred.evaluate(x)
  p=mix(I,al);A=mix(J,al)
  if two and ref_alpha:A=np.column_stack([A,I[n:]-I[:n]])
  if mode=='review':
   transform=lambda v:np.sqrt(v.clip(1e-12*ytwo))
   wts=1/(2*transform(p))
   diff=fo-transform(p);A=A*wts[:,None];target=fo
  else:
   f=.12 if early else .045
   denom=np.sqrt(r.sigma**2+(f*(np.maximum(y,0)+2*p)/3)**2+((.17 if early else .012)*ytwo)**2)
   wts=1/denom
   diff=(y-p)*wts;A=A*wts[:,None];target=y*wts
   transform=lambda v:v*wts
  loss=float(diff@diff);H=A.T@A;b=A.T@diff
  for attempt in range(6):
   delta=solve(H+np.diag((np.diag(H)+1e-5)*damp),b,assume_a='pos',check_finite=False)
   dx=delta[:len(x)]
   for block in par.blocks:
    kind,ix=block[:2]
    if kind=='xyz':
     cart=m.cell.matrix@block[-1]@dx[ix];dist=np.linalg.norm(cart)
     if dist>.32:dx[ix]*=.32/dist
    if kind=='uiso':dx[ix]=np.clip(dx[ix],-1.0,.95)
    if kind=='scale':dx[ix]=np.clip(dx[ix],-.7,.7)
    if kind in ('chol','log_tensor'):dx[ix]=np.clip(dx[ix],-.4,.4)
   xx=np.clip(x+dx,lo,hi)
   aa=float(np.clip(al+np.clip(delta[-1],-.12,.12),.001,.999)) if two and ref_alpha else al
   mi,y1,_=pred.evaluate(xx,False);err=target-transform(mix(y1,aa))
   if err@err<loss:
    x=xx;al=aa;damp=max(damp*.35,1e-6);break
   damp*=6.
  else:break
  if 1-err@err/loss<2e-6:break
 mm,sc,_=par.unpack(x)
 pred.validate_site_multiplicities(mm)
 for a in mm.atoms:a.refine_xyz=True
 return mm,float(al),float(sc)
def resort(m):
 # Numerically infer relative scattering power from the U fit, within equal multiplicity.
 m=copy.deepcopy(m);mult=mults(m)
 for k in set(mult):
  ids=[i for i,a in enumerate(m.atoms) if mult[i]==k and a.element in ('C','N','O','F')]
  if len(ids)<2:continue
  strength=lambda i:Z(m.atoms[i].element)*np.exp(-8*(m.atoms[i].u_iso-.025))
  labels=sorted([m.atoms[i].element for i in ids],key=Z)
  for i,e in zip(sorted(ids,key=strength),labels):
   a=m.atoms[i]
   if e!=a.element:
    a.u_iso=float(np.clip(a.u_iso+np.log(Z(e)/Z(a.element))/8,.006,.09));a.element=e
 return number(m)
def order(k):
 j=W/'run'/k/os.environ['ACTIVE_LAW']
 meta,c,sg,r,s=load(k)
 a=json.loads((j/'order.json').read_text());T=np.array(next(x['T'] for x in meta['laws'] if x['id']==a['law']))
 return j,meta,c,sg,r,s,a,T
