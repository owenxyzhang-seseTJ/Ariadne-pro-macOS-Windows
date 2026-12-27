"""Experimental incidence model. No access to deposited coordinates, residuals or fractions."""
import numpy as np, gemmi as g, json
from scipy.sparse import csr_matrix
from scipy.optimize import nnls
from pathlib import Path
from ariadne_xtal import Cell,Reflections
from ariadne_xtal.scattering import atomic_form_factor
ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(p.read_text())
def simplex(a,eps=.001):
 x=np.maximum(np.asarray(a,float),eps);return x/x.sum()
def weighted_positive(A,y,prior=1e-5):
 # A weak ridge picks the minimum-norm decomposition in rank-deficient cases.
 scale=np.linalg.norm(A)/np.sqrt(A.shape[1])
 Q=np.vstack((A,prior*scale*np.eye(A.shape[1])))
 rhs=np.r_[y,np.zeros(A.shape[1])]
 return nnls(Q,rhs,maxiter=100)[0]
def merge(x,y,sig,n):
 w=np.maximum(sig,1e-10)**-2
 den=np.bincount(x,w,minlength=n)
 avg=np.bincount(x,w*y,minlength=n)/np.maximum(den,1e-30)
 return avg,1/np.sqrt(np.maximum(den,1e-30)),den>0
class Mixed:
 def __init__(self,a,data,rows):
  self.meta=a;self.c=c=Cell(*a['cell']);self.sg=sg=g.SpaceGroup(a['sg']);self.d=int(a['domains'])
  take=rows[data['index']]
  self.h,self.j=np.unique(data['h'][take],axis=0,return_inverse=True);self.j=self.j.ravel()
  self.y=data['y'][rows];self.s=data['sig'][rows];self.group=data['group'][rows];self.tag=data['component'][take];self.i=(np.cumsum(rows)-1)[data['index'][take]]
  self.n=len(self.y);self.m=len(self.h);self.size=np.bincount(self.i);self.last=np.cumsum(self.size)-1
  self.q=c.stol_sq(self.h);self.absent=np.asarray([sg.operations().is_systematically_absent(h.tolist())for h in self.h])
  self.ones=np.ones_like(self.i,dtype=float)
  self.fo=np.sqrt(self.y.clip(0));self.ed=np.linalg.norm(self.fo);self.eu=self.fo.sum()
  self.row_atom=np.bincount(self.i*self.d+self.tag,(~self.absent[self.j]).astype(float),minlength=self.n*self.d).reshape(self.n,self.d)
  assert np.all(self.size>0) and self.tag.max()<self.d
  # Algebraic identifiability ignoring phases. Repeated occurrences of same index count once per term.
  key=self.i*self.m+self.j
  idx=np.unique(key,return_inverse=True)[1].ravel()
  B=np.bincount(idx*self.d+self.tag,minlength=(idx.max()+1)*self.d).reshape(-1,self.d)
  self.rank=int(np.linalg.matrix_rank(B))
  self.tied=[(i+1,j+1)for i in range(self.d)for j in range(i+1,self.d) if np.array_equal(B[:,i],B[:,j])]
  self.sigma0=max(1.e-4,np.median(self.s)*.06)
  self.weights=1./(self.s**2+(.045*np.maximum(self.y,0))**2+self.sigma0**2)
 def matrix(self,a):
  return csr_matrix((np.asarray(a)[self.tag],(self.i,self.j)),shape=(self.n,self.m))
 def components(self,power):
  return np.bincount(self.i*self.d+self.tag,power[self.j],minlength=self.n*self.d).reshape(self.n,self.d)
 def initial(self):
  # Estimate relative domain scales from shell-matched intensity averages.
  q=np.bincount(self.i,self.q[self.j])/self.size
  A=self.row_atom;y=self.y
  a=simplex(np.ones(self.d));rank=np.linalg.matrix_rank(A)
  shared=[]
  sections=np.array_split(np.argsort(q),max(4,len(q)//360))
  for step in range(5):
   block=np.empty(len(q))
   for ids in sections:
    est=np.sum(y[ids])/max(1.e-10,np.sum(A[ids]@a))
    block[ids]=max(est,.003*y.mean(),self.sigma0*.1)
   normal=y/block
   if rank>1:
    speed=weighted_positive(A,np.clip(normal,-.3,9.),.08)
    a=simplex(.26*a+.74*simplex(speed),.025)
  # If two components are measured separately at identical h, profile their ratio directly.
  single=np.where(self.size==1)[0];u=np.full((self.d,self.m),np.nan)
  for k in range(self.d):
   ids=single[self.tag[self.last[single]]==k]
   mean,err,used=merge(self.j[self.last[ids]],y[ids],self.s[ids],self.m)
   sel=used&(mean>3*err)&~self.absent;u[k,sel]=mean[sel]
  for i in range(self.d):
   for j in range(i):
    keep=np.isfinite(u[i])&np.isfinite(u[j])
    if sum(keep)<30:continue
    ratio=np.log(u[i,keep]/u[j,keep]);v=np.eye(self.d)[i]-np.eye(self.d)[j]
    shared.append((v,np.median(ratio),min(len(ratio),300)))
  if shared:
   M=np.eye(self.d)*5;b=M@np.log(a)
   for v,t,n in shared:M+=n*np.outer(v,v);b+=n*t*v
   a=simplex(np.exp(np.linalg.solve(M,b)),.003)
  return a
 def proxy(self,kind,a):
  # Build a work-only starting amplitude distribution for phasing.
  if kind in ('plain','clean'):
   ids=np.where(self.size==1)[0] if kind=='clean' else np.arange(self.n)
   x=self.last[ids];coeff=np.asarray(a)[self.tag[x]] if kind=='clean' else np.ones(len(ids))
   avg,sig,observed=merge(self.j[x],self.y[ids]/coeff,self.s[ids]/coeff,self.m)
   use=observed&~self.absent
   if not use.any():return None
   return Reflections(self.h[use],avg[use],sig[use])
  M=self.matrix(a);target=M.T.tocsr()
  present=~self.absent
  den=M@present.astype(float)
  # Weighted mean and non-negative multiplicative deconvolution with an inactive prior at absence indices.
  w=np.sqrt(self.weights);w=np.clip(w,np.quantile(w,.05),np.quantile(w,.95))
  value=np.maximum(self.y,0)
  base=target@(w*value)/np.maximum(target@(w*den),1e-12)
  x=base.copy();x[self.absent]=0
  e=target@w;dg=np.maximum(e,1.e-12)
  for i in range(18):
   y=M@x
   ratio=value/np.maximum(y,.04*self.s+1e-10)
   step=(target@(w*np.clip(ratio,0,5)))/dg
   x=x*(.12+.88*step)
   x[present]=.995*x[present]+.005*base[present]
  var=(M.multiply(M)).T@(self.s**-2)
  sig=np.minimum(1.e10,np.maximum(var,1.e-20)**-.5)
  return Reflections(self.h,x,sig)
 def diagnostics(self,a):
  demo=self.proxy('clean',a);fraction=float(np.mean(self.size>1))
  return dict(**{key:self.meta[key]for key in ('cell','sg','Z','counts','formula','wavelength','domains','n_work','n_selection')},work_support=self.m,work_groups=len(set(self.group)),overlap=round(fraction,5),contribution_count=np.bincount(self.size)[1:].tolist(),isolated_by_domain=np.bincount(self.tag[self.last[self.size==1]],minlength=self.d).tolist(),isolated_independent=len(demo)if demo is not None else 0,initial_weights=np.round(a,4).tolist(),incidence_rank=self.rank,identical_columns=self.tied,dmin_A=round(float(self.c.d_spacing(self.h).min()),4),fraction_gt2sig=round(float(np.mean(self.y>2*self.s)),4))
def load_mixture(k,base=ROOT):
 p=Path(base)/'study'/k;a=read(p/'input.json')
 q=dict(np.load(p/'measured.npz'))
 return a,Mixed(a,q,q['work']),Mixed(a,q,~q['work'])
