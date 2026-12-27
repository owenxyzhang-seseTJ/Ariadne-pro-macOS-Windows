"""Refine a chemical assignment by permuting identities within the inferred graph counts.
No test or reference imports. All trials use the same positions, domain fraction and signed measurements.
"""
from motifs import *
from math import factorial,prod
from itertools import combinations,product
import sys
def assignments(m):
 L,M,ids,G,bonds=graph(m)
 groups=[i for i in G.values() if len(set(L[j] for j in i))>1]
 total=prod(factorial(len(I))//prod(factorial(n) for n in Counter(L[i] for i in I).values()) for I in groups)
 def arr(c,n):
  if not n:yield ();return
  for e in sorted(c):
   if not c[e]:continue
   q=c.copy();q[e]-=1
   for t in arr(q,n-1):yield (e,)+t
 def exact():
  for values in product(*(arr(Counter(L[i] for i in I),len(I)) for I in groups)):
   l=L.copy()
   for group,values0 in zip(groups,values):
    for i,e in zip(group,values0):l[i]=e
   yield tuple(l)
 def swaps():
  yield tuple(L)
  for I in groups:
   for i,j in combinations(I,2):
    if L[i]!=L[j]:
     q=L.copy();q[i],q[j]=q[j],q[i]
     yield tuple(q)
 return groups,total,(exact() if total<=12000 else swaps())
def screened(m,r,T,alpha,groups,labels,shift):
 L=typed(m);n=len(r);h=np.vstack([r.hkl,r.hkl@T.T]);q=m.cell.stol_sq(h)
 fo=np.sqrt(np.maximum(0.,r.intensity));fc=structure_factors(m,h)
 sites=[j for I in groups for j in I]
 options=sorted({(j,lab[j]) for lab in labels for j in sites if lab[j]!=L[j]})
 data=[]
 for j,e in options:
  a=m.atoms[j];u=a.u_iso
  w=np.clip(u+shift*np.log(Z(e)/Z(L[j]))/8,.0003,.20)
  ph=sum(np.exp(2j*np.pi*(h@pos)) for pos,_ in unique_sites(m,a))
  data.append(ph*(atomic_form_factor(e,q)*np.exp(-8*np.pi**2*q*w)-atomic_form_factor(L[j],q)*np.exp(-8*np.pi**2*q*u)))
 A=np.stack(data)
 # Use separate real matrices so the screen remains portable between BLAS backends.
 B=np.column_stack((A.real,A.imag))
 z=np.array([[lab[j]==e for j,e in options] for lab in labels],float)
 norm=fo@fo;loss=np.empty(len(labels))
 for k in range(0,len(z),80):
  x=z[k:k+80]@B
  a,b=np.split(x,2,axis=1)
  v=(a+fc.real)**2+(b+fc.imag)**2;v1,v2=np.split(v,2,axis=1)
  f=np.sqrt((1-alpha)*v1+alpha*v2)
  loss[k:k+len(x)]=np.sqrt(np.maximum(0,1-(f@fo)**2/(np.sum(f*f,axis=1)*norm)))
 return [int(i) for i in np.argsort(loss)[:8]]
def attempt(m,ref,r,s,T,alpha):
 groups,n,options=assignments(m);labels=list(options)
 base=metrics(ref,r,s,T,alpha)
 best=metrics(m,r,s,T,alpha);out=m
 logs=[];which=[]
 if len(labels)>1:
  for shift in [0.,1.]:
   which+=screened(m,r,T,alpha,groups,labels,shift)
  for i in sorted(set(which)):
   if tuple(typed(m))==labels[i]:continue
   trial,edits=apply(m,[str(j+1)+'='+e for j,e in enumerate(labels[i]) if e!=typed(m)[j]])
   trial=refit(trial,r,T,alpha);fit1=metrics(trial,r,s,T,alpha)
   passed=fit1['work']-base['work']<=.003 and bounds(trial)<=bounds(ref)
   logs.append(dict(n=i,edits=edits,stats=fit1,passed=passed))
   if passed and fit1['work']<best['work']-1.e-7:out=trial;best=fit1
 assert inventory(m)==inventory(out)
 return out,dict(count_space=n,screened=len(labels) if len(labels)>1 else 0,refits=len(logs),trials=logs,groups=[[int(i+1) for i in I] for I in groups],selection=best)
def fuse(k):
 d,meta,c,sg,r,s,cmd,T=order(k);dest=W/'revision'/k;path=dest/'hybrid_lock.json'
 if path.exists():return
 j=json.loads((dest/'confirm.json').read_text());orig=json.loads((d/'lock.json').read_text());alpha=orig['alpha']
 m0=read_structure(d/'before.json')
 choices={}
 if orig['action']=='accept':choices['site']=(orig['proposal']['work'],d/'final.json')
 if j['graph']['action']=='accept':choices['graph']=(j['graph']['trial']['work'],dest/'graph.json')
 if choices:
  choice=min(choices,key=lambda t:choices[t][0]);m=read_structure(choices[choice][1])
 else:choice='unchanged';m=m0
 write_structure(m,dest/'combined.json')
 data=dict(choice=choice,combined=metrics(m,r,s,T,alpha))
 for name,model in [('hybrid',m),('group_numeric',m0),('group_greedy',read_structure(d/'controls/greedy.json'))]:
  v,row=attempt(model,m0,r,s,T,alpha)
  write_structure(v,dest/(name+'.json'));write_structure(v,dest/(name+'.cif'))
  data[name]=row
 print(k,choice,*(str(h)+' '+str(x['screened'])+' '+str(x['refits'])+' '+str(round(x['selection']['work'],6)) for h,x in data.items() if h not in ['choice','combined']),flush=True)
 locked(path,data)
if __name__=='__main__':
 for k in sys.argv[1:]:fuse(k)
