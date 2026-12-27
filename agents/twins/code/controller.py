"""One context may branch at either the coordinate or identity stage and revisit rejected models."""
from amend import *
def interface(k):
 q=definitions(k);search=defs(k)[1]
 search['inputSchema']['properties']['strategy']['enum'].extend(['project','project_restart'])
 search['description']='project = eight joint twin-intensity projection starts and heavy core assembly for nearly equal components. project_restart uses eight new starts. '+search['description']
 pair=dict(name='reassess',description='For a proposed relabel trial (even if rejected), release coordinates, domain fraction and atomic displacements from identical starting values for both identities. Reapply the same gate. Examine the results before choosing.',inputSchema=dict(type='object',properties=dict(case=dict(type='string',enum=[k]),trial=dict(type='string',description='A1 or another relabel trial ID'),evidence=dict(type='string',maxLength=540)),required=['case','trial','evidence'],additionalProperties=False))
 return [q[0],search]+q[1:-1]+[pair,q[-1]]
class Controller(Amend):
 def timer(self):
  return dict(search=6-len(self.data['search']),reassess=2-len(self.data.get('comparisons',[])),**super().timer())
 def do(self,name,a):
  if name=='solve':
   if a.get('strategy')=='project_restart' and not any(q['strategy']=='project' and q['law']==a.get('law') for q in self.data['search']):raise ValueError('Use project first.')
   return Session.do(self,name,a)
  if name!='reassess':
   out=super().do(name,a)
   if name=='survey' and 'observations' in out:
    out['past_actions']=[dict(strategy=v['strategy'],law=v['law'],added=v.get('added',[]))for v in self.data['search']]
    out['existing_tests']=[dict(trial=v['trial'],parent=v['parent'],accepted=v['accepted'])for v in self.data['tests']]
   return out
  if a['case']!=self.k:raise ValueError('Only the current experiment is available.')
  if self.lock.exists():return dict(final=read(self.lock))
  self.data['calls']+=1
  if self.timer()['reassess']<1:raise ValueError('Comparison budget used.')
  trial=next((t for t in self.data['tests'] if t['trial']==a['trial']),None)
  if trial is None:raise ValueError('Provide the ID from a previous relabel call.')
  rows=self.data.setdefault('comparisons',[])
  if any(t['trial']==trial['trial'] for t in rows):raise ValueError('Already reassessed.')
  tag=trial['parent'];z=self.cands[tag];al=z['alpha'];self.activate(z['law'])
  d,meta,c,sg,r,s,cmd,T=order(self.k)
  m=read_structure(self.io/(tag+'.json'));v=copy.deepcopy(m)
  for i,orig,new in trial['edits']:
   assert v.atoms[i-1].element==orig
   v.atoms[i-1].element=new
  assert inventory(m)==inventory(number(v))
  models=[];summaries=[]
  for mol in [m,v]:
   fitted,aa,_=fit(mol,r,T,al,steps=22,mode='review')
   fitted=refit(fitted,r,T,aa)
   assert inventory(fitted)==inventory(m)
   summaries.append(metrics(fitted,r,s,T,aa));models.append(fitted)
  orig,new=summaries;delta=new['work']-orig['work'];ok=bool(delta<=.003 and new['U_bounds']<=orig['U_bounds'])
  ix=str(len(rows)+1);orig_id='D'+ix;alt_id='J'+ix
  self.record(orig_id,models[0],z['law'],orig['alpha'],'joint_parent',tag)
  if ok:self.record(alt_id,models[1],z['law'],new['alpha'],'joint_proposal',tag)
  else:write_structure(models[1],self.io/(alt_id+'_rejected.json'))
  row=dict(trial=trial['trial'],parent=tag,original=orig_id,alternative=alt_id if ok else None,passed=ok,paired=summaries,delta_work=delta,edits=trial['edits'],evidence=a['evidence'])
  rows.append(row);return dict(result=row,remaining=self.timer())
