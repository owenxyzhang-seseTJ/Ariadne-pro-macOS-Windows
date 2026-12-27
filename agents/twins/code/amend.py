from session import *
from shells import shell_model,cycle,eff,neighbours
from counter import greedy
import contextlib,traceback,itertools
def definitions(k):
 q=defs(k)
 def spec(n,desc,**fields):
  p=dict(case=dict(type='string',enum=[k]),**fields)
  return dict(name=n,description=desc,inputSchema=dict(type='object',properties=p,required=list(p),additionalProperties=False))
 txt=dict(type='string');cnt=dict(type='integer',minimum=1,maximum=12);ids=dict(type='array',items=dict(type='integer',minimum=1))
 ev=dict(type='string',maxLength=580,description='Concise observation tied to numerical or structural evidence.')
 def array(**fields):return dict(type='array',items=dict(type='object',properties=fields,required=list(fields),additionalProperties=False))
 lig=array(element=txt,number=cnt,distance=dict(type='number',minimum=1.01,maximum=3.99))
 shells=array(sites=ids,element=txt,ligands=lig,shape=dict(type='string',enum=['octahedral','tetrahedral','free']))
 return [q[0],spec('inspect','Read contacts, symmetry orbits and groups. Use full for the entire structure, anchors for the largest elements or defects for suspicious sites.',candidate=txt,view=dict(type='string',enum=['full','anchors','defects'])),
  spec('coordinate','Assign explicit metal/center site types and define coordination shells. Each sites array contains one or more center IDs, element is their NEW element, ligands are per center with target number and distance in angstrom. Use octahedral or tetrahedral for regular homoleptic fragments. Use free for independent neighbour distance selection or an empty ligand list to fix only the center. Other positions are fitted by scattering. Works on general positions. Example for two centers: [{"sites":[2,3],"element":"Si","ligands":[{"element":"O","number":4,"distance":1.62}],"shape":"tetrahedral"}]. Only request motifs supported by the actual formula and distances.',candidate=txt,shells=shells,evidence=ev),
  spec('reconstruct','Use the current assignment, remove deficient and clashing atoms and fill new peaks from twin difference maps. Retain assigned shell identities if available. This makes a new model with refitted positions and fraction.',candidate=txt,evidence=ev),
  spec('challenge','Independently test competing light-site exchanges with numerical fits and profile uncertain graph positions. Returns the best numerical rival under the work objective. Compare with your chemistry. One invocation per structure.',candidate=txt,evidence=ev),
  spec('relabel','Test a complete count-preserving reassignment at fixed coordinates. Use S followed by global site number, or G followed by group number. All elements are allowed, e.g. ["S20=S","S21=P"]. Include all changes at once. IDs are local to the inspected candidate.',candidate=txt,changes=dict(type='array',items=txt,maxItems=200),evidence=ev),
  q[-1]]
def loose(m,commands):
 L,M,ids,G,_=graph(m);new=L.copy();seen=set()
 for s in commands:
  x=re.fullmatch(r'([GS])([1-9][0-9]*)\s*=\s*([A-Z][a-z]?)',s.strip())
  if not x or x[3] not in L:raise ValueError('Use S12=N for a site or G3=P for a group, with an available element.')
  ids=G.get(int(x[2]),[]) if x[1]=='G' else [int(x[2])-1]
  if not ids or max(ids)>=len(L) or seen.intersection(ids):raise ValueError('Unknown or repeated site.')
  for i in ids:new[i]=x[3]
  seen.update(ids)
 if Counter(zip(M,L))!=Counter(zip(M,new)):
  raise ValueError('Rebalance within each multiplicity. Required '+str(Counter(L))+' but got '+str(Counter(new)))
 q=copy.deepcopy(m);ed=[]
 for i,e in enumerate(new):
  if e!=L[i]:ed.append([i+1,L[i],e]);q.atoms[i].element=e
 if not ed:raise ValueError('No changes.')
 return number(q),ed
class Amend(Session):
 def timer(self):
  return dict(coordinate=3-len(self.data.get('frames',[])),reconstruct=2-len(self.data.get('cycles',[])),challenge=1-len(self.data['profiles']),relabel=5-len(self.data['tests']))
 def table(self):return [compact(q) for q in sorted(self.cands.values(),key=lambda z:z['sel'])]
 def do(self,name,a):
  if a['case']!=self.k:raise ValueError('Use this case only')
  if name=='finish':return super().do(name,a)
  if self.lock.exists():return dict(final=read(self.lock))
  self.data['calls']+=1
  if name=='survey':
   if self.obs is None:self.obs=screen(self.k);dump(self.path/'screen.json',self.obs)
   return dict(observations=self.obs,ranking=self.table(),available=self.timer())
  if self.obs is None:raise ValueError('Call survey first.')
  tag=a['candidate']
  if tag not in self.cands:raise ValueError('Choose an existing candidate from survey.')
  z=self.cands[tag];al=z['alpha'];self.activate(z['law']);d,meta,c,sg,r,s,cmd,T=order(self.k)
  m=read_structure(self.io/(tag+'.json'));fixed=self.data.setdefault('fixed',{}).get(tag,{})
  if name=='inspect':
   if tag not in self.data['inspected']:self.data['inspected'].append(tag)
   nb=neighbours(m)
   if a['view']=='full':idx=range(len(m.atoms))
   elif a['view']=='anchors':idx=[i for i,t in enumerate(m.atoms) if Z(t.element)>10]
   else:idx=[i for i,t in enumerate(m.atoms) if t.u_iso<.002 or t.u_iso>.080 or nb[i][0][1]<1.075 or (t.element in ['C','N','O'] and nb[i][0][1]>1.85)]
   details=describe(m)
   return dict(summary=compact(z),formula=meta['formula'],Z=meta['Z'],guide='S numbers follow element symbols. @ distances in angstrom. x gives symmetry multiplicity. Contacts include periodic images. Group labels may combine unlike elements. H omitted.',contacts=[details[i] for i in idx],groups=features(m) if a['view']=='full' else [],fixed_for_reconstruction=fixed,remaining=self.timer())
  if tag not in self.data['inspected']:raise ValueError('Inspect the candidate first.')
  if name not in self.timer() or self.timer()[name]<=0:raise ValueError('Action budget used. See survey.')
  if name in ('coordinate','reconstruct'):
   bucket=self.data.setdefault('frames' if name=='coordinate' else 'cycles',[]);tid=('H' if name=='coordinate' else 'R')+str(1+len(bucket))
   if name=='coordinate':
    model,info=shell_model(m,a['shells'],r,T,al);locks=info['locked_types'];count=2
   else:model=m;info={};locks=fixed;count=3
   row=dict(id=tid,parent=tag,instruction=a,template=info,iterations=[]);bucket.append(row);self.save()
   with (self.path/(tid+'.log')).open('w') as f,contextlib.redirect_stdout(f):
    x,aa=cycle(model,r,s,T,al,locks,count,self.path/'physical',tid,row['iterations'])
   self.data['fixed'][tid]=locks;u=self.record(tid,x,z['law'],aa,name,tag)
   return dict(candidate=compact(u),placements=info.get('placed',[]),available=self.timer())
  if name=='challenge':
   g,hist=greedy(m,r,T,al);gg,numeric=attempt(g,m,r,s,T,al);prof,pure=attempt(m,m,r,s,T,al)
   options=[(metrics(v,r,s,T,al)['work'],i,v) for i,v in enumerate([m,g,gg,prof]) if bounds(v)<=bounds(m)]
   v,ix,out=min(options,key=lambda t:t[:2]);ed=[[i+1,a0,a1] for i,(a0,a1) in enumerate(zip(typed(m),typed(out))) if a0!=a1]
   row=dict(parent=tag,evidence=a['evidence'],edits=ed,history=hist,stages=[numeric,pure],screened=numeric['screened']+pure['screened']+sum(t['screened'] for t in hist),refits=numeric['refits']+pure['refits']+sum(t['refits'] for t in hist))
   self.data['profiles'].append(row);z1=self.record('P1',out,z['law'],al,'challenge',tag)
   self.data['fixed']['P1']={i:e for i,e in fixed.items() if out.atoms[int(i)-1].element==e}
   return dict(candidate=compact(z1),changes=ed,refits=row['refits'],screened=row['screened'],available=self.timer())
  if name=='relabel':
   trial,ed=loose(m,a['changes']);x=refit(trial,r,T,al);y=metrics(x,r,s,T,al);delta=y['work']-z['work']
   passed=bool(delta<=.003 and bounds(x)<=bounds(m));tid='A'+str(len(self.data['tests'])+1)
   t=dict(trial=tid,parent=tag,edits=ed,delta_work=delta,fit=y,accepted=passed,evidence=a['evidence']);self.data['tests'].append(t)
   if passed:
    self.record(tid,x,z['law'],al,'relabel',tag);self.data['fixed'][tid]={i:e for i,e in fixed.items() if x.atoms[int(i)-1].element==e}
   else:write_structure(x,self.io/(tid+'_rejected.json'))
   return dict(trial=t,remaining=self.timer())
  raise ValueError('Unknown action')
def seed(k,m,law,alpha,origin,source):
 s=Amend(k)
 if (s.path/'start.json').exists():return
 d=s.path/law;d.mkdir(exist_ok=True)
 dump(d/'order.json',dict(law=law,minor=alpha,case=k))
 s.obs=screen(k);q=s.record('M01',m,law,alpha,origin)
 dump(s.path/'start.json',dict(origin=origin,source=source,case=k,utc=now()))
 s.save();print(k,compact(q),flush=True)
