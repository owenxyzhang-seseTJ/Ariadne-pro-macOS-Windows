"""Continuous interaction. The model chooses every next action based on real results in this case."""
from worker import *
from screen import screen
from review import locked,compact,geom
from datetime import datetime,timezone
import subprocess,re
def now():return datetime.now(timezone.utc).isoformat()
def read(p):return json.loads(p.read_text())
def defs(case):
 def spec(n,desc,**fields):
  p=dict(case=dict(type='string',enum=[case]),**fields)
  return dict(name=n,description=desc,inputSchema=dict(type='object',properties=p,required=list(p),additionalProperties=False))
 ev=dict(type='string',maxLength=420,description='Factual reason citing observed evidence.')
 opt=dict(type='string',description='A candidate ID such as M01 or A1.')
 return [
  spec('survey','Inspect work-set diagnostics, candidate laws, composition and past decisions.'),
  spec('solve','Execute a fresh numerical search and return ranked diagnostics. orbit = heavy seed, dual = direct phasing, many_orbits = joint substructures, phase_restart = independent dual-space starts, free_origin = symmetry recovery, density = sparse density starts, regrow = anchor expansion and collision repair, tetrahedron = coordination-constrained rebuild. Each strategy is available once per law. For regrow specify one or two anchor elements in center and ligand. For tetrahedron supply a central element, ligand element and target distance in angstrom. Otherwise use empty strings and 0 for unused parameters.',law=dict(type='string',enum=['L1','L2','L3']),strategy=dict(type='string',enum=['orbit','dual','many_orbits','phase_restart','free_origin','density','regrow','tetrahedron']),minor=dict(type='number',minimum=.01,maximum=.50),center=dict(type='string'),ligand=dict(type='string'),distance=dict(type='number'),evidence=ev),
  spec('inspect','Read the periodic contacts, angles, chemical groups, displacement parameters and work fit. Inspect the selected candidate before making a proposal or finishing.',candidate=opt),
  spec('test','Test element changes against the original M candidate with fixed positions and domain fraction. Submit a list such as ["S5=N","S9=C"] or group instructions ["G4=N","G7=C"]. Changes conserve counts by multiplicity. Use only M candidates here. Only validated models become available.',candidate=opt,changes=dict(type='array',items=dict(type='string'),maxItems=180),evidence=ev),
  spec('profile','Once only. Hold group element totals of this candidate fixed, enumerate unresolved within-group assignments and re-fit a shortlist. Inspect the current assignment first. Useful to distinguish sites in topologically ambiguous groups.',candidate=opt,evidence=ev),
  spec('finish','Final irrevocable choice. Inspect candidate first. For an unsolved case, give the best available candidate or NONE if empty.',candidate=opt,status=dict(type='string',enum=['candidate','unresolved']),evidence=ev)]
class Session:
 def __init__(self,k):
  assert re.fullmatch('B[0-9]{2}',k)
  self.k=k;self.path=W/'run'/k;self.path.mkdir(exist_ok=True,parents=True)
  self.state=self.path/'state.json';self.lock=self.path/'lock.json'
  self.data=read(self.state) if self.state.exists() else dict(candidates={},search=[],tests=[],profiles=[],inspected=[],calls=0)
  self.cands=self.data['candidates']
  self.obs=read(self.path/'screen.json') if (self.path/'screen.json').exists() else None
  self.io=self.path/'exports';self.io.mkdir(exist_ok=True)
 def save(self):
  tmp=self.state.with_suffix('.part')
  dump(tmp,self.data)
  tmp.replace(self.state)
 def timer(self):return dict(search=6-len(self.data['search']),tests=4-len(self.data['tests']),profile=1-len(self.data['profiles']))
 def activate(self,l):
  if l not in [u['id'] for u in self.obs['candidates']]:raise ValueError('Choose an available law.')
  os.environ['ACTIVE_LAW']=l
  d=self.path/l;d.mkdir(exist_ok=True)
  return d
 def record(self,tag,m,l,al,source,parent=None):
  self.activate(l);d,meta,c,sg,r,s,cmd,T=order(self.k)
  assert inventory(m)==meta['counts']
  z=dict(id=tag,law=l,origin=source,parent=parent,**metrics(m,r,s,T,al),**geom(m))
  self.cands[tag]=z;write_structure(m,self.io/(tag+'.json'));return z
 def table(self):
  rows=sorted(self.cands.values(),key=lambda z:z['sel'])
  return [compact(q) for q in rows[:5]+[t for t in rows[5:] if not t['id'].startswith('M')]]
 def do(self,name,a):
  if a.get('case')!=self.k:raise ValueError('Not available.')
  if self.lock.exists():return dict(final=read(self.lock))
  self.data['calls']+=1
  if name=='survey':
   if self.obs is None:self.obs=screen(self.k);dump(self.path/'screen.json',self.obs)
   return dict(observations=self.obs,ranking=self.table(),history=[q['strategy'] for q in self.data['search']],available=self.timer())
  if self.obs is None:raise ValueError('Call survey first.')
  if name=='solve':
   l=a['law'];method=a['strategy'];d=self.activate(l);q=self.data['search']
   if self.timer()['search']<=0:raise ValueError('Choose from the existing models or mark unresolved.')
   if any(v['strategy']==method and v['law']==l for v in q):raise ValueError('Already executed for this law. Choose another strategy.')
   al=float(a['minor']);assert .01<=al<=.5
   if method not in ['project','project_restart','orbit','dual','many_orbits','phase_restart','free_origin','density','regrow','tetrahedron']:raise ValueError('Select a listed strategy.')
   if method in ['regrow','tetrahedron']:
    if not any(z['law']==l for z in self.cands.values()):raise ValueError('Need an existing model for this law first.')
    if a['center'] not in self.obs['counts']:raise ValueError('Missing center element.')
    if method=='tetrahedron' and (a['ligand'] not in self.obs['counts'] or not 1.<float(a['distance'])<3.2):raise ValueError('Specify a tetrahedral geometry with a ligand and realistic bond length.')
   job=dict(a,utc=now(),index=len(q)+1,route={'regrow':'substructure','tetrahedron':'fragment'}.get(method,method),coordination=4 if method=='tetrahedron' else 0,geometry='tetrahedron' if method=='tetrahedron' else '')
   q.append(job);self.save()
   spec=d/('order%d.json'%len(q));dump(spec,job);dump(d/'order.json',job);dump(d/'decision.json',job)
   prior={f.stem for f in (d/'models').glob('*.metrics')};log=self.path/('job%d.log'%len(q))
   with log.open('w') as fp:
    ran=subprocess.run([sys.executable,'-u',str(W/'code/worker.py'),self.k,str(spec)],stdout=fp,stderr=subprocess.STDOUT,env=dict(os.environ,ACTIVE_LAW=l))
   added=[];d,meta,c,sg,r,s,b,T=order(self.k)
   # Preserve numerical files separately. Refitting U here is identical for all exposed candidates.
   curr=[u for u in pool(d) if u['tag'] not in prior]
   seq=1+sum(j.startswith('M') for j in self.cands)
   for u in curr[:3]:
    m=read_structure(d/'models'/(u['tag']+'.json'))
    if inventory(m)!=meta['counts']:continue
    m=refit(m,r,T,u['alpha'])
    added.append(compact(self.record('M%02d'%seq,m,l,u['alpha'],method,u['tag'])));seq+=1
   job.update(exit=ran.returncode,diagnostic_count=len(curr),added=[u['id'] for u in added])
   return dict(strategy=method,new=added,ranking=self.table(),available=self.timer(),execution='completed' if not ran.returncode else 'kernel stopped, retained any complete models')
  tag=a['candidate']
  if name=='finish' and not self.cands and tag=='NONE' and a['status']=='unresolved':
   return locked(self.lock,dict(case=self.k,status='unresolved',candidate='NONE',evidence=a['evidence']))
  if tag not in self.cands:raise ValueError('Choose one candidate listed in the results.')
  z=self.cands[tag];al=z['alpha'];self.activate(z['law']);d,meta,c,sg,r,s,cmd,T=order(self.k)
  m=read_structure(self.io/(tag+'.json'))
  if name=='inspect':
   if tag not in self.data['inspected']:self.data['inspected'].append(tag)
   return dict(summary=compact(z),formula=meta['formula'],Z=meta['Z'],guide='S labels use the numbers after the element. Distances are in angstrom. x is site multiplicity. Groups ignore provisional light element identity, list contacts per site, and may contain several different elements. U is in square angstrom. H is omitted.',contacts=describe(m),groups=features(m),available=self.timer())
  if tag not in self.data['inspected']:raise ValueError('Inspect this candidate first.')
  if name=='test':
   if self.timer()['tests']<=0:raise ValueError('Chemical trial limit reached.')
   if not tag.startswith('M'):raise ValueError('Specify an original M model with all changes together.')
   trial,edits=changes(m,a['changes'])
   if not edits:raise ValueError('Use finish to retain a model.')
   trial=refit(trial,r,T,al);a1=metrics(trial,r,s,T,al);delta=a1['work']-z['work']
   accepted=delta<=.003 and bounds(trial)<=bounds(m)
   tid='A'+str(len(self.data['tests'])+1)
   out=dict(trial=tid,parent=tag,edits=edits,delta_work=delta,fit=a1,accepted=accepted,evidence=a['evidence'])
   if accepted:self.record(tid,trial,z['law'],al,'chemical',tag)
   else:write_structure(trial,self.io/(tid+'_rejected.json'))
   self.data['tests'].append(out)
   return dict(result=out,ranking=self.table(),available=self.timer())
  if name=='profile':
   if not self.timer()['profile']:raise ValueError('Profile already evaluated.')
   if tag.startswith('A'):base=read_structure(self.io/(z['parent']+'.json'))
   else:base=m
   model,row=attempt(m,base,r,s,T,al);edits=[[j+1,s0,t] for j,(s0,t) in enumerate(zip(typed(m),typed(model))) if s0!=t]
   self.data['profiles'].append(dict(parent=tag,evidence=a['evidence'],edits=edits,**row))
   self.record('P1',model,z['law'],al,'permutation',tag)
   return dict(numerical_trials=row['screened'],refits=row['refits'],changes=edits,selected=compact(self.cands['P1']),available=self.timer())
  if name=='finish':
   if a['status'] not in ('candidate','unresolved'):raise ValueError('Specify candidate or unresolved.')
   for suff in ('.json','.cif'):write_structure(m,self.path/('final'+suff))
   return locked(self.lock,dict(case=self.k,candidate=tag,status=a['status'],model=z,T=T.tolist(),evidence=a['evidence'],remaining=self.timer()))
  raise ValueError('Unlisted tool.')
