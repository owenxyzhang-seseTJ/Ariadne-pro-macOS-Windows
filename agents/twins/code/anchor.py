"""Composition-constrained recovery from the most strongly scattering peaks."""
from sortfit import *
from itertools import combinations
def anchor_candidates(m,r,T,alpha,limit=20):
 # Enumerate heavy element counts within each full-multiplicity group, fit each on the same low-resolution subset.
 sub=select_work(r,m.cell,2900);op=len(m.operations);zr=sorted(set(Z(a.element) for a in m.atoms),reverse=True)
 keep=min(zr[0]*.65,max(16,zr[0]*.40))
 el=[a.element for a in m.atoms if Z(a.element)>keep]
 n=len(el);els=list(dict.fromkeys(el))
 if n>14 or len(els)>2:return []
 n0=el.count(els[0]);ids=list(range(n));ret=[]
 choices=[tuple(ids)] if len(els)==1 else list(combinations(ids,n0))
 for mask in choices[:limit]:
  core=copy.deepcopy(m);core.atoms=core.atoms[:n]
  for i,a in enumerate(core.atoms):
   a.element=els[int(i not in mask)];a.u_iso=.021
  try:
   core,aa,_=fit(number(core),sub,T,alpha,steps=12,mode='grow')
   v=metric_from(amps(core,sub.hkl,T,aa),sub.intensity)['L2'];ret.append((v,aa,core))
  except Exception:traceback.print_exc()
 return sorted(ret,key=lambda x:x[0])
def fill_core(core,r,T,a,counts,method=0):
 m=copy.deepcopy(core);short=select_work(r,m.cell,4550)
 for round0 in range(24):
  if inventory(m)==counts:break
  p,values=map_peaks(m,r,T,a,style=(method if round0<7 else round0%3))
  goal=max(4,min(19,int(.47*len(m.atoms))))
  n=add(m,counts,p,limit=goal,minsep=1.18 if round0<9 else 1.03,sp=False)
  if not n:break
  m,a,_=fit(m,short,T,a,steps=7,mode='grow')
 return m,a
def improve(m,alpha,r,s,T,counts,tag,out,iters=6):
 m0=m;best=10
 for j in range(iters+1):
  m,alpha,_=fit(m,r,T,alpha,steps=11,mode='full')
  z=metrics(m,r,s,T,alpha)
  print(tag,'cycle',j,round(z['work'],5),round(z['sel'],5),round(alpha,4),coherence(m),flush=True)
  if z['work']<best:
   best=z['work'];bestm=copy.deepcopy(m);bestalpha=alpha
   write_structure(m,out/(tag+'.json'));dump(out/(tag+'.metrics'),dict(tag=tag,**z))
  if j==iters:break
  m=rank_mass(m,11.)
  nb=neighbours(m);rm=set()
  for i,lst in enumerate(nb):
   for a,di in lst:
    if di>1.04:break
    if i in rm or a in rm:continue
    rm.add(max([i,a],key=lambda t:(-Z(m.atoms[t].element),m.atoms[t].u_iso)))
  candidates=[i for i,t in enumerate(m.atoms) if (t.u_iso>.1 or (j%2==1 and t.u_iso>.076)) and Z(t.element)<21]
  rm.update(sorted(candidates,key=lambda i:-m.atoms[i].u_iso)[:max(len(counts),len(m.atoms)//6)])
  if not rm:
   if typed(m)==typed(bestm):break
   continue
  m.atoms=[a for i,a in enumerate(m.atoms) if i not in rm];number(m)
  m,alpha,_=fit(m,r,T,alpha,steps=6,mode='grow')
  p,v=map_peaks(m,r,T,alpha,style=j%3)
  add(m,counts,p,len(rm)+4,minsep=1.1,sp=False)
  if inventory(m)!=counts:break
 return bestm,bestalpha
def assemble(k,law,source,kind,number0):
 d=W/'development'/k;inp=d/kind;out=d/'anchor';out.mkdir(exist_ok=True)
 meta,c,sg,r,s=load(k);T=np.array(next(x['T'] for x in meta['laws'] if x['id']==law))
 m=read_structure(inp/(source+'.json'));a=json.loads((inp/(source+'.stats')).read_text())['alpha']
 tab=anchor_candidates(m,r,T,a)
 print(k,'cores',[(round(v,4),round(w,4),typed(t)) for v,w,t in tab[:4]],flush=True)
 for j,(v,w,core) in enumerate(tab[:number0]):
  name=source+'c'+str(j);write_structure(core,out/(name+'_core.json'))
  f,aa=fill_core(core,r,T,w,meta['counts'])
  if inventory(f)!=meta['counts']:continue
  write_structure(f,out/(name+'_initial.json'))
  improve(f,aa,r,s,T,meta['counts'],name,out)
if __name__=='__main__':assemble(*sys.argv[1:5],int(sys.argv[5]))
