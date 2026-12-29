"""Root-nuclear reassignment with relaxed atom types at fully occupied sites."""
from joint import *
from review import neighbours
from scipy.optimize import linear_sum_assignment
from chemistry import refit
def coherence(m):
 U=[a.u_iso for a in m.atoms];bad=sum(v>.10 or v<.00035 for v in U)
 return [bad,geom(m)['close_under_0_95'],geom(m)['isolated_CN']]
def rank_mass(m,coefficient=8.):
 b=copy.deepcopy(m);w=mults(b)
 for j in set(w):
  ids=np.where(w==j)[0];atoms=[b.atoms[i] for i in ids]
  order=np.argsort([-Z(a.element)*np.exp(-coefficient*(a.u_iso-.023)) for a in atoms])
  labels=sorted([a.element for a in atoms],key=Z,reverse=True)
  for i,e in zip(order,labels):
   a=atoms[i]
   if e!=a.element:
    a.u_iso=float(np.clip(a.u_iso+np.log(Z(e)/Z(a.element))/coefficient,.004,.12));a.element=e
 return number(b)
def try_refine(k,l,m,alpha,tag,out,iters=5):
 meta,c,sg,r,s=load(k);T=np.array(next(q['T'] for q in meta['laws'] if q['id']==l))
 sub=select_work(r,c,2850)
 assert inventory(m)==meta['counts']
 best=10;kept=None
 for i in range(iters):
  active=sub if i<2 and len(r)>3500 else r
  m,alpha,_=fit(m,active,T,alpha,steps=10 if i<2 else 14,mode='full')
  z=metrics(m,r,s,T,alpha)
  print(tag,i,round(z['work'],5),round(z['sel'],5),round(alpha,4),coherence(m),[(a.label,round(float(a.u_iso),3)) for a in m.atoms[:6]],flush=True)
  if z['work']<best:
   best=z['work'];kept=(copy.deepcopy(m),alpha)
   write_structure(m,out/(tag+'.json'));dump(out/(tag+'.metrics'),dict(tag=tag,**z))
  q=rank_mass(m,9. if i%2==0 else 13.)
  if typed(m)==typed(q) and active is r:break
  m=q
 return kept
if __name__=='__main__':
 k,l,d0=sys.argv[1:4];d=W/'development'/k/d0;out=W/'development'/k/'fit';out.mkdir(exist_ok=True)
 for tag in sys.argv[4:]:
  m=read_structure(d/(tag+'.json'))
  alpha=json.loads((d/(tag+'.stats')).read_text())['alpha']
  try_refine(k,l,m,alpha,tag+'_'+d0,out)
