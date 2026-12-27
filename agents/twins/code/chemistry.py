"""Chemistry decisions validated against work data, without test or reference access."""
from review import *
import re
def specs(spec,info,stage):
 return [spec('candidates','Show numerical candidates ordered by independent selection L2; lower is better.'),
         spec('sites','Read the periodic local geometry and displacement parameters for a listed candidate.',tag=dict(type='string')),
         spec('lock','Commit a candidate and all element changes simultaneously, or declare unresolved. Valid submission is irreversible.',tag=dict(type='string'),status=dict(type='string',enum=['candidate','unresolved']),changes=dict(type='array',items=dict(type='string'),maxItems=180),evidence=info)]
def describe(m):
 nb=neighbours(m);mult=mults(m);L=typed(m);out=[]
 xyz=np.vstack([np.array([q[0] for q in unique_sites(m,a)]) for a in m.atoms])%1
 im=np.array(list(product(range(-1,2),repeat=3)))
 mat=m.cell.matrix
 tree=cKDTree((xyz[None]+im[:,None]).reshape(-1,3)@mat.T)
 pts=np.array([a.frac%1 for a in m.atoms])@mat.T
 _,ix=tree.query(pts,k=5)
 for i,a in enumerate(m.atoms):
  nn=[]
  for j,d in nb[i]:
   b=m.atoms[j]
   cutoff=3.18 if (g.Element(a.element).is_metal or g.Element(b.element).is_metal) else (2.32 if max(Z(a.element),Z(b.element))>11 else 1.92)
   if d<=cutoff:nn.append('%s%d@%.3f'%(L[j],j+1,d))
  if len(nn)>=2:
   n=min(3,len(nn));v=tree.data[ix[i,1:n+1]]-pts[i]
   v/=np.linalg.norm(v,axis=1)[:,None]
   ang=np.arccos(np.clip((v@v.T)[np.triu_indices(n,1)],-1.,1.))*180/np.pi
   nn.append('angles='+','.join('%.1f'%x for x in ang))
  out.append('%s%d x%d U%.4f %s'%(a.element,i+1,mult[i],a.u_iso,' '.join(nn)))
 return out
def apply(m,edits):
 q=copy.deepcopy(m);L=typed(m);cast=[];seen=set()
 for e in edits:
  v=re.fullmatch(r'(?:[A-Za-z]+)?([1-9]\d*)\s*=\s*([CNOF])',e.strip())
  if not v:raise ValueError('Use site=element, for example 7=O')
  i=int(v[1])-1;new=v[2]
  if i in seen or i>=len(L) or L[i] not in ['C','N','O','F']:raise ValueError('Only change each listed light site at most once: '+e)
  seen.add(i)
  if L[i]!=new:cast.append([i+1,L[i],new])
  q.atoms[i].element=new
 mult=mults(m)
 if Counter(zip(mult,L))!=Counter(zip(mult,typed(q))):raise ValueError('Preserve counts within each multiplicity. Input counts '+str(Counter(L))+' but got '+str(Counter(typed(q))))
 return number(q),cast
def refit(m,r,T,alpha):
 return fit(m,r,T,alpha,steps=15,mode='review',fixed=True,ref_alpha=False)[0]
def dispatch(k,d,name,a,stage):
 j,meta,c,sg,r,s,cmd,T=order(k)
 path=d/'lock.json'
 if path.exists():return {'locked':k,'status':json.loads(path.read_text())['action']}
 if name=='candidates':
  pool=rows(d);source=d/'pool2.json'
  if not source.exists():dump(source,pool)
  return dict(case=k,formula=meta['formula'],Z=meta['Z'],sg=meta['sg'],cell=meta['cell'],nonH_unit_cell=meta['counts'],initial=cmd['route'],followup=json.loads((d/'reorder.json').read_text())['action'],candidates=[compact(z) for z in json.loads(source.read_text())[:5]])
 if not (d/'pool2.json').exists():raise ValueError('First call candidates.')
 pool=json.loads((d/'pool2.json').read_text())
 z=next((z for z in pool[:5] if z['tag']==a['tag']),None)
 if not z:raise ValueError('Select a listed candidate.')
 p=d/'fixed';p.mkdir(exist_ok=True);fp=p/(z['tag']+'.json')
 if name=='sites':
  if not fp.exists():
   m=read_structure(d/'models'/(z['tag']+'.json'));m=refit(m,r,T,z['alpha']);write_structure(m,fp)
  m=read_structure(fp)
  return dict(tag=z['tag'],formula=meta['formula'],notes='Index follows element. x is multiplicity, U in A^2, @ in A. Neighbours include symmetry images. Angles in degrees among the first two or three neighbours (12,13,23). H omitted.',sites=describe(m))
 if not fp.exists():raise ValueError('Call sites on this tag first.')
 if a.get('status') not in ('candidate','unresolved'):raise ValueError('Specify candidate or unresolved')
 m=read_structure(fp);assert inventory(m)==meta['counts']
 prop,changes=apply(m,a['changes'])
 al=z['alpha'];before=metrics(m,r,s,T,al);action='keep';q=m
 if changes:prop=refit(prop,r,T,al)
 after=metrics(prop,r,s,T,al)
 if a['status']=='unresolved':action='unresolved'
 elif changes:
  if after['work']-before['work']<=.003 and bounds(prop)<=bounds(m):
   action='accept';q=prop
  else:action='reject'
 for t,m0 in [('before',m),('proposed',prop),('final',q)]:
  write_structure(m0,d/(t+'.json'));write_structure(m0,d/(t+'.cif'))
 res=locked(path,dict(case=k,tag=z['tag'],T=T.tolist(),alpha=al,reported=a['status'],action=action,edits=changes,evidence=a['evidence'],before=before,proposal=after,delta_work=after['work']-before['work']))
 return dict(locked=k,action=action,changes=len(changes),delta_work=round(res['delta_work'],6))
