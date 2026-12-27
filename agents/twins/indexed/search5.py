"""Six fixed search interventions for mixed intensities, plus common original-observation refits."""
from mixture import *
from jointfit import *
from joint import Joint
from worker import pool,work
from restart import Restart
from dual import Dual
from sparse import Sparse
from freephase import Free
from flip import Flip
from orbit import select_work
import traceback,resource,sys,time,contextlib,shutil
NAMES='AIDPJF'
class Observe(Joint):
 def __init__(self,k,work,a,over=1.15):
  super().__init__(k,'single',over)
  self.raw=work;self.mix=a
  assert np.array_equal(self.uniq,work.h)
 def projection(self,z,alpha,kind='joint'):
  # Richardson-Lucy step on intensity sums. Never split an unresolved group by division at equal weights.
  r=self.raw;a=self.mix
  if z%4==1:a=simplex(.4*a+.6*np.full_like(a,1./r.d))
  if z%4==2:a=simplex(a*np.exp(np.random.default_rng(9080+z).normal(0,.37,r.d)),.015)
  blur=[.72,.24,1.55,2.5,.05,1.2][z%6]
  env=np.maximum(self.exp,1.e-9)*np.exp(2*blur*self.q)
  val=np.clip(self.y/env,0,35.);val[self.absent]=0.
  norm=self.size**2/max(1.e-8,val@self.scale)
  base=(val*norm).astype('f')
  M=r.matrix(a).multiply(env[None,:]).tocsr()
  den=np.maximum(M@(~r.absent).astype(float),1.e-10)
  G=M.multiply((1./den)[:,None]).astype('f').tocsr();G.sort_indices()
  target=np.clip(r.y/den,0,40.)
  ok=((~r.absent)[r.j]).astype(float)
  mask=np.bincount(r.i,ok)>0;target[~mask]=0.
  # Treat systematic absences as exact zeros. Normalize the adjoint at repeated observations.
  wt=np.clip(1./(1.+(r.s/den)**2),.06,1.)
  wt[~mask]=0
  A=G.T.tocsr();den2=A@wt
  R=A.multiply(wt[None,:]).multiply((1/np.maximum(den2,1.e-9))[:,None]).astype('f').tocsr()
  aim=(target*norm).astype('f')
  support=~self.absent
  self._goal=aim;self._operator=G
  self._normal=np.linalg.norm(np.sqrt(aim))
  self._valid=support
  # A deliberately mild pull toward the static inverse varies by numerical start.
  blend=[.0,.08,.18,.02,.0,.12][z%6]
  floor=1.e-8*norm
  dc=np.sqrt(norm)*sum(n*Z(t)for t,n in self.meta['counts'].items())/np.sqrt(sum(n*Z(t)**2 for t,n in self.meta['counts'].items()))
  def step(F,relax):
   flat=F.ravel();values=flat[self.rep];power=values.real**2+values.imag**2
   power[self.absent]=0
   ratio=aim/np.maximum(G@power,floor)
   x=power*(R@ratio)
   target=(1-blend)*x+blend*base
   target[self.absent]=0
   g=np.sqrt(np.maximum(target,0)/np.maximum(power,1e-10))
   v=flat[self.ind]*g[self.src];zero=flat[0];F*=relax;flat[self.ind]=v
   if z%4 in (1,3):flat[0]=min(max(zero.real,0.),dc*1.5)
   return F
  return step,base
 def observed_error(self,F):
  cur=np.abs(F.ravel()[self.rep])**2;cur[self.absent]=0.
  obs=np.sqrt(self._operator@cur);f=np.sqrt(self._goal)
  return float(np.linalg.norm(f-obs*(f@obs/max(obs@obs,1e-8)))/max(self._normal,1e-8))
def init_arm(k,arm,r,s,a):
 mode={'I':'clean','A':'plain'}.get(arm,'full')
 dr=ROOT/'run'/k/arm;data=r.proxy(mode,a);val=s.proxy('full',a)
 obs=read(ROOT/'diagnostics'/(k+'.json'))
 if data is None or (mode=='clean' and len(data)<obs['minimum_isolated']):return False
 for label,t in [('work',data),('selection',val)]:
  np.savez(dr/(label+'.npz'),h=t.hkl,y=t.intensity,sig=t.sigma)
 z=dict(case=k,law='single',minor=0.,center='',ligand='',distance=0,strategy='many_orbits'if arm=='P' else 'dual',evidence='Independent indexed intervention')
 for u in ['order','decision']:dump(dr/(u+'.json'),z)
 return True
def collect_raw(k,arm,r,s,a,dr):
 d=dr/'models';d.mkdir(exist_ok=True)
 if arm=='J':
  variant=Observe(k,r,a);model=[]
  for z in range(14):
   score,rho,end=variant.phase(z,0.,325,'observed')
   pts,h=peaks(rho);u=Structure(r.c,[],r.sg.xhm(),r.meta['wavelength'])
   add(u,r.meta['counts'],pts,limit=180,minsep=1.05,sp=(z%2==1))
   if not len(u.atoms):continue
   actual=metric_from(amp(u,r,a),r.y)['L2']
   print(z,round(score,5),round(end,5),round(actual,5),len(u.atoms),flush=True)
   if inventory(u)==r.meta['counts']:model.append((actual,z,u))
   elif max(map(Z,r.meta['counts']))>=15:
    core=copy.deepcopy(u);core.atoms=[x for x in core.atoms if Z(x.element)>=max(15,.6*max(map(Z,r.meta['counts'])))]
    if core.atoms:model.append((actual+.15,z,core))
   if actual<.24 and z>3:break
  return [('projection'+str(z),u) for err,z,u in sorted(model,key=lambda v:v[0])[:4]]
 if arm=='P':
  work(k,read(dr/'order.json'))
 elif arm=='F':
  if r.sg.is_centrosymmetric():Sparse(k,1.19).seek(25,201,395)
  elif r.sg.number==4:Flip(k,1.14).seek(20,2070,580)
  else:Free(k).build(20,135,365)
 else:
  Restart(k).build(17,0,270)
  if not pool(dr) or pool(dr)[0]['sel']>.26:Dual(k).generate(8,175)
 return [(z['tag'],read_structure(d/(z['tag']+'.json')))for z in pool(dr)[:3]]
def execute(k,arm):
 assert arm in NAMES and len(arm)==1
 out=ROOT/'products'/k/arm;out.mkdir(exist_ok=True,parents=True)
 if (out/'complete.json').exists():return
 dr=ROOT/'run'/k/arm;dr.mkdir(exist_ok=True,parents=True)
 os.environ['ACTIVE_LAW']=arm
 tic=time.process_time();v=dict(case=k,arm=arm,exit=0,errors=[],candidates=[],unavailable=False)
 meta,r,s=load_mixture(k);a=r.initial()
 with open(out/'kernel.log','a')as f,contextlib.redirect_stdout(f),contextlib.redirect_stderr(f):
  try:
   available=init_arm(k,arm,r,s,a);v['unavailable']=not available
   raw=collect_raw(k,arm,r,s,a,dr)if available else []
  except Exception as ex:
   v['exit']=1;v['errors'].append(type(ex).__name__+' '+str(ex)[:200]);traceback.print_exc();raw=[]
  v['raw_count']=len(raw)
  def finish(tag,m,frac):
   if inventory(m)!=r.meta['counts']:
    m,frac=fill_subset(m,r,frac,r.meta['counts'])
   if inventory(m)!=r.meta['counts']:raise ValueError('Incomplete count after map growth')
   m1,b=polish_grouped(m,r,s,frac,repeat=2 if arm=='J' else 1)
   z=summarize(m1,r,s,b);uid='C'+str(1+len(v['candidates']))
   write_structure(m1,out/(uid+'.json'));v['candidates'].append(dict(id=uid,tag=tag,**z))
   print(tag,z,flush=True)
  for tag,m in raw:
   try:finish(tag,copy.deepcopy(m),a)
   except Exception as ex:v['errors'].append(type(ex).__name__+' '+str(ex)[:200]);traceback.print_exc()
   if len(v['candidates'])>=2 and min(x['work']for x in v['candidates'])<.14:break
  if raw and (not v['candidates']or min(x['work']for x in v['candidates'])>.12) and max(map(Z,r.meta['counts']))>=15:
   for tag,m in raw[:2]:
    try:
     core=copy.deepcopy(m);core.atoms=[p for p in core.atoms if Z(p.element)>=max(15,.52*max(map(Z,r.meta['counts'])))]
     if not core.atoms or len(core.atoms)==len(m.atoms):continue
     core,b=fit_grouped(number(core),r,a,steps=12,mode='grow',warm=True)
     finish(tag+'_regrown',core,b)
    except Exception as ex:v['errors'].append(type(ex).__name__+' '+str(ex)[:200]);traceback.print_exc()
    if v['candidates']and min(x['work']for x in v['candidates'])<.14:break
 v['candidates'].sort(key=lambda u:u['sel']);v['kernel_cpu_s']=time.process_time()-tic
 v['count']=len(v['candidates']);v['candidates']=v['candidates'][:3]
 tmp=out/'complete.part';dump(tmp,v);tmp.replace(out/'complete.json')
 print(k,arm,v['exit'],v['count'],len(v['errors']),round(v['kernel_cpu_s'],3),flush=True)
if __name__=='__main__':
 if len(sys.argv)==2:
  i=int(sys.argv[1]);execute('B%02d'%(1+i//6),NAMES[i%6])
 else:execute(sys.argv[1],sys.argv[2])
