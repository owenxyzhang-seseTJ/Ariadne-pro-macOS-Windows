"""Pre-audit controls at each frozen endpoint. No reference or audit import."""
from chemistry import *
import sys
from itertools import combinations
def greedy(m,r,T,al,cap=12):
 """Screen every same-multiplicity transposition analytically with U fixed; refit top 3 and iterate."""
 hist=[];best=m
 for step in range(cap):
  m=best;L=typed(m);mult=mults(m)
  edges=[(i,j) for i,j in combinations(range(len(L)),2) if L[i] in ('C','N','O','F') and L[j] in ('C','N','O','F') and L[i]!=L[j] and mult[i]==mult[j]]
  if not edges:break
  h=np.vstack([r.hkl,r.hkl@T.T]);n=len(r);q=m.cell.stol_sq(h)
  ff={e:atomic_form_factor(e,q) for e in set(L)}
  def basis(a):
   phase=0.
   for pos,_ in unique_sites(m,a):phase=phase+np.exp(2j*np.pi*(h@pos))
   return phase*np.exp(-8*np.pi**2*q*a.u_iso)
  A=[basis(t) for t in m.atoms]
  fc=sum(b*ff[e] for b,e in zip(A,L))
  def loss(f):
   return metric_from(np.sqrt((1-al)*abs(f[:n])**2+al*abs(f[n:])**2),r.intensity)['L2']
  base=loss(fc)
  trial=sorted((loss(fc+(A[i]-A[j])*(ff[L[j]]-ff[L[i]])),i,j) for i,j in edges)
  fits=[]
  for coarse,i,j in trial[:3]:
   q1=copy.deepcopy(m)
   q1.atoms[i].element=L[j];q1.atoms[j].element=L[i];number(q1)
   q1=refit(q1,r,T,al)
   v=metric_from(amps(q1,r.hkl,T,al),r.intensity)['L2']
   if bounds(q1)<=bounds(m):fits.append((v,i,j,q1))
  stop=not fits or min(fits)[0]>=base-1.e-6
  hist.append(dict(step=step+1,screened=len(edges),refits=min(3,len(edges)),L2=base,proposals=[[i+1,j+1,v] for v,i,j,_ in fits],stop=bool(stop)))
  if stop:break
  v,i,j,best=min(fits)
 return best,hist
def counters(k):
 d,meta,c,sg,r,s,cmd,T=order(k);rec=json.loads((d/'lock.json').read_text())
 target=d/'controls';target.mkdir(exist_ok=True)
 if (target/'results.json').exists():return
 m=read_structure(d/'final.json');al=rec['alpha']
 before=read_structure(d/'before.json')
 pool=json.loads((d/'pool2.json').read_text());auto=pool[0]
 first=json.loads((d/'pool1.json').read_text())[0]
 base={}
 for tag,z in [('automatic',auto),('first',first)]:
  if z['tag']==rec['tag']:model=before
  else:model=refit(read_structure(d/'models'/(z['tag']+'.json')),r,T,z['alpha'])
  write_structure(model,target/(tag+'.json'));base[tag]=dict(tag=z['tag'],**metrics(model,r,s,T,z['alpha']))
 alt,_,_=fit(m,r,None,0,14,mode='full')
 write_structure(alt,target/'single.json');base['single']=metrics(alt,r,s,None,0)
 gm,hist=greedy(before,r,T,al)
 write_structure(gm,target/'greedy.json');base['greedy']=dict(history=hist,**metrics(gm,r,s,T,al))
 # Same-geometry ablation: only switch off the predicted second domain and refit the scale.
 base['one_fixed']=metrics(m,r,s,None,0)
 dump(target/'results.json',base)
 print(k,[(v,round(z['sel'],4)) for v,z in base.items()],flush=True)
if __name__=='__main__':counters(sys.argv[1])
