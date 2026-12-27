"""Noise-weighted projection and matched independent controls for a twin pair."""
from anchor import *
from chemistry import refit
from shells import eff
def polish(m,r,s,T,a,steps=3):
 small=select_work(r,m.cell,3600)
 option=[]
 for i in range(steps):
  m,a,_=fit(number(m),small if not i else r,T,a,steps=9 if not i else 12,mode='full')
  option.append((metrics(m,r,s,T,a)['work'],a,copy.deepcopy(m)))
  if i+1==steps:break
  if len(set(mults(m)))>1:
   m=rank_mass(m,9.)
  else:
   zz=eff(m,small if not i else r,T,a,list(range(len(m.atoms))),.028 if not i else None)
   labels=sorted(typed(m),key=Z)
   for ix,e in zip(np.argsort(zz),labels):
    site=m.atoms[ix]
    if e!=site.element:
     site.u_iso=float(np.clip(site.u_iso+np.log(Z(e)/Z(site.element))/11.,.008,.08));site.element=e
 _,a,m=min(option,key=lambda z:z[0])
 return refit(m,r,T,a),a
def projection_run(k,law,a,kind,root,folder,skip=0):
 assert kind in ('joint','independent')
 root.mkdir(exist_ok=True,parents=True);folder.mkdir(exist_ok=True,parents=True)
 p=Joint(k,law,1.13);T,r,s=p.T,p.r,p.s
 p.search(root,skip,skip+8,a,240,kind)
 sols=sorted([json.loads(q.read_text()) for q in root.glob(kind+'*.stats')],key=lambda t:(t['low_resolution'],t['tag']))
 successes=[]
 for x in sols:
  if not x['complete']:continue
  model=read_structure(root/(x['tag']+'.json'))
  if inventory(model)!=p.meta['counts']:continue
  tag='proj_'+x['tag']
  try:
   j,aa=polish(copy.deepcopy(model),r,s,T,a)
   if inventory(j)==p.meta['counts']:
    save(folder,tag,j,r,s,T,aa);successes.append(tag)
  except Exception:traceback.print_exc()
  if len(successes)==1 and max(map(Z,typed(model)))>=15:
   try:
    threshold=max(15.,.4*max(map(Z,typed(model))))
    core=copy.deepcopy(model);core.atoms=[t for t in core.atoms if Z(t.element)>=threshold]
    if core.atoms and len(core.atoms)<len(model.atoms):
     core,aa,_=fit(number(core),select_work(r,p.c,3600),T,a,steps=12,mode='grow')
     core,aa=fill_core(core,r,T,aa,p.meta['counts'])
     if inventory(core)==p.meta['counts']:
      j,aa=polish(core,r,s,T,aa)
      if inventory(j)==p.meta['counts']:save(folder,tag+'_grown',j,r,s,T,aa)
   except Exception:traceback.print_exc()
  if len(successes)==2:break
 if not successes:raise ValueError('No complete candidate from projection')
 return successes
if __name__=='__main__':
 k,law,a,kind=sys.argv[1:5]
 f=W/'contrast'/k/(law+'_'+kind)
 projection_run(k,law,float(a),kind,f/'raw',f/'models')
