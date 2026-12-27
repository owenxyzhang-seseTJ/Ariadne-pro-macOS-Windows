"""Case-bound tool selections for explicitly indexed overlap measurements."""
from chem5 import *
from review import locked,compact
from pathlib import Path
import shutil,os
NAMES='AIDPJF'
def interface(k):
 txt=dict(type='string');tag=dict(type='string',description='An identifier returned by solve, repair or a chemical test.')
 evidence=dict(type='string',maxLength=610,description='Brief experimental observation tied to the decision.')
 def spec(name,desc,**kw):
  fields=dict(case=dict(type='string',enum=[k]),**kw)
  return dict(name=name,description=desc,inputSchema=dict(type='object',properties=fields,required=list(fields),additionalProperties=False))
 return [
 spec('survey','Read exposure counts, input composition, overlap, estimated scales, rank and current decisions.'),
 spec('solve','Choose a measured-data intervention. A terminal indices, I isolated spots, D deconvolved direct search, P heavy substructure, J projection onto measured sums, F floating-origin or charge flipping. A query reveals the selection-ranked candidates for this numerical action. Three distinct actions allowed.',branch=dict(type='string',enum=list(NAMES)),evidence=evidence),
 spec('inspect','Read periodic distances, multiplicities, local contacts and element-blind groups for a model.',candidate=tag,view=dict(type='string',enum=['all','defects','anchors'])),
 spec('repair','Omit specific sites and regrow from the mixed work difference map. Remove fewer than 42 percent of independent sites. New site numbering. Two requests.',candidate=tag,sites=dict(type='array',items=dict(type='integer',minimum=1),minItems=1),evidence=evidence),
 spec('relabel','Give all proposed element changes at fixed positions in one list. Use S17=N for a single site or G4=C for all members. Conserve unit cell counts. Up to four proposals.',candidate=tag,changes=dict(type='array',items=txt,minItems=1,maxItems=180),evidence=evidence),
 spec('reassess','Compare both assignments in a previous relabel trial, including a rejected trial, with free positions, displacement and mixture fractions. Up to two paired refinements.',trial=txt,evidence=evidence),
 spec('challenge','Construct a numerical rival through greedy C/N/O/F exchanges and work refits. One challenge.',candidate=tag,evidence=evidence),
 spec('finish','Freeze an inspected candidate and mark candidate for complete recovery or unresolved for uncertainty. Supply NONE for an empty pool only.',candidate=txt,status=dict(type='string',enum=['candidate','unresolved']),evidence=evidence)]
def short(v):
 q=compact(v)
 q['fractions']=[round(v,5)for v in q['fractions']]
 return q
class Controller:
 def __init__(self,k):
  self.k=k;self.d=d=W/'run'/k;self.d.mkdir(exist_ok=True,parents=True)
  self.meta,self.r,self.s=load_mixture(k,W)
  self.state=d/'state.json';self.lock=d/'lock.json';self.io=d/'exports';self.io.mkdir(exist_ok=True)
  self.data=read(self.state)if self.state.exists()else dict(calls=0,search=[],inspected=[],candidates={},tests=[],comparisons=[],repairs=[],rivals=[])
  self.cands=self.data['candidates']
 def save(self):
  tmp=self.d/'state.part';dump(tmp,self.data);tmp.replace(self.state)
 def left(self):
  return {k:n-len(self.data[t]) for k,t,n in [('solve','search',3),('repair','repairs',2),('relabel','tests',4),('reassess','comparisons',2),('challenge','rivals',1)]}
 def record(self,name,m,a,kind,parent=None):
  assert inventory(m)==self.meta['counts'] and name not in self.cands
  write_structure(m,self.io/(name+'.json'))
  v=dict(id=name,action=kind,parent=parent,**summarize(m,self.r,self.s,a))
  self.cands[name]=v;return short(v)
 def do(self,name,x):
  if x.get('case')!=self.k:raise ValueError('Use only this case.')
  if self.lock.exists():return dict(frozen=True)
  self.data['calls']+=1;r,s=self.r,self.s
  if name=='survey':
   obs=read(W/'diagnostics'/(self.k+'.json'));dump(self.d/'screen.json',obs)
   return dict(survey=obs,actions=[v['branch'] for v in self.data['search']],ranking=[short(z) for z in sorted(self.cands.values(),key=lambda q:q['sel'])],existing_trials=[z['trial'] for z in self.data['tests']],remaining=self.left())
  if not (self.d/'screen.json').exists():raise ValueError('Observe survey first.')
  if name in self.left() and self.left()[name]<=0:raise ValueError('Requested budget used.')
  if name=='solve':
   b=x['branch']
   if b not in list(NAMES)or any(t['branch']==b for t in self.data['search']):raise ValueError('Choose a different listed intervention.')
   loc=W/'products'/self.k/b
   if not (loc/'complete.json').exists():
    import sys,subprocess
    log=self.d/('compute_'+b+'.log')
    with log.open('a') as fh:
     proc=subprocess.run([sys.executable,'-u',str(W/'code/search5.py'),self.k,b],stdout=fh,stderr=subprocess.STDOUT,cwd=W)
    if proc.returncode or not (loc/'complete.json').exists():raise ValueError('Numerical action incomplete. See local compute log.')
   q=read(loc/'complete.json');assert q['case']==self.k and q['arm']==b
   row=dict(branch=b,order=len(self.data['search'])+1,evidence=x['evidence'],added=[],unavailable=q['unavailable'],exit=q['exit']);self.data['search'].append(row)
   for t in q['candidates']:
    m=read_structure(loc/(t['id']+'.json'))
    key='M%02d'%(1+sum(v.startswith('M') for v in self.cands));z=self.record(key,m,t['fractions'],b)
    assert abs(self.cands[key]['sel']-t['sel'])<2.e-6
    row['added'].append(key)
   return dict(action=b,candidates=[short(self.cands[i])for i in row['added']],insufficient_isolated=q['unavailable'],available=self.left())
  if name=='finish'and x['candidate']=='NONE'and not self.cands and self.data['search']and x['status']=='unresolved':
   return locked(self.lock,dict(**x,remaining=self.left()))
  trial=None
  if name=='reassess':
   trial=next((t for t in self.data['tests']if t['trial']==x['trial']),None)
   if not trial or any(z['trial']==x['trial'] for z in self.data['comparisons']):raise ValueError('Name a previous trial not yet assessed.')
   tag=trial['parent']
  else:tag=x['candidate']
  if tag not in self.cands:raise ValueError('Choose a returned candidate.')
  v=self.cands[tag];m=read_structure(self.io/(tag+'.json'));a=v['fractions']
  if name=='inspect':
   if tag not in self.data['inspected']:self.data['inspected'].append(tag)
   view=x['view'];nb=neighbours(m);contacts=describe(m)
   ids=[i for i,t in enumerate(m.atoms) if view=='all' or (view=='anchors'and Z(t.element)>10)or (view=='defects' and (t.u_iso<.002 or t.u_iso>.08 or nb[i][0][1]<1.06 or (Z(t.element)<=9 and nb[i][0][1]>1.9)))]
   return dict(fit=short(v),unit_cell=self.meta['counts'],format='The number after the element is the S index, x denotes orbit multiplicity, U in square angstrom, @ distances in angstrom. Groups can contain different elements.',sites=[contacts[i] for i in ids],groups=features(m) if view=='all' else [],available=self.left())
  if tag not in self.data['inspected']:raise ValueError('Inspect the candidate first.')
  if name=='repair':
   p=self.data['repairs'];z=dict(candidate=tag,sites=x['sites'],evidence=x['evidence'],result=None);p.append(z);self.save()
   u,b=rescue(m,r,s,a,x['sites']);key='R'+str(len(p))
   y=self.record(key,u,b,'repair',tag);z['result']=key
   return dict(result=y,available=self.left())
  if name=='challenge':
   u,hist=greedy(m,r,a);ed=[[i+1,b,c]for i,(b,c)in enumerate(zip(typed(m),typed(u)))if b!=c]
   self.data['rivals'].append(dict(parent=tag,edits=ed,history=hist,evidence=x['evidence']))
   return dict(result=self.record('P1',u,a,'challenge',tag),changes=ed,refits=sum(z['refits']for z in hist),available=self.left())
  if name=='relabel':
   q,ed=exchange(m,x['changes']);q,_=fit_grouped(q,r,a,steps=15,mode='review',fixed=True,refine_pop=False)
   z=summarize(q,r,s,a);tid='A'+str(1+len(self.data['tests']))
   passed=gate(v,z)
   row=dict(trial=tid,parent=tag,edits=ed,delta_work=z['work']-v['work'],accepted=passed,fit=short(z),evidence=x['evidence'])
   self.data['tests'].append(row)
   if passed:self.record(tid,q,a,'relabel',tag)
   else:write_structure(q,self.io/(tid+'_rejected.json'))
   return dict(trial=row,available=self.left())
  if name=='reassess':
   q=copy.deepcopy(m)
   for i,pre,post in trial['edits']:
    assert q.atoms[i-1].element==pre
    q.atoms[i-1].element=post
   y0,a0=fit_grouped(m,r,a,steps=22,mode='review')
   y1,a1=fit_grouped(number(q),r,a,steps=22,mode='review')
   z0=summarize(y0,r,s,a0);z1=summarize(y1,r,s,a1)
   ok=gate(z0,z1);idx=str(1+len(self.data['comparisons']))
   t=self.record('D'+idx,y0,a0,'paired_original',tag)
   if ok:t2=self.record('J'+idx,y1,a1,'paired_alternative',tag)
   else:write_structure(y1,self.io/('J'+idx+'_rejected.json'));t2=short(z1)
   info=dict(original=t,alternative=t2,passed=ok,trial=trial['trial'],delta_work=z1['work']-z0['work'],evidence=x['evidence'])
   self.data['comparisons'].append(info)
   return dict(comparison=info,available=self.left())
  if name=='finish':
   if x['status'] not in ('candidate','unresolved'):raise ValueError('Invalid outcome.')
   for suff in ('.json','.cif'):write_structure(m,self.d/('final'+suff))
   return locked(self.lock,dict(**x,model=v,remaining=self.left()))
  raise ValueError('Unrecognized action')
