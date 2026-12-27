"""Read an indexed sum of intensities, and divide observations by incidence components."""
from pathlib import Path
import json,re
import numpy as np
import gemmi as g
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from collections import Counter
def metadata(b):
 def n(t):return float(g.cif.as_number(b.find_value(t) or '?'))
 def s(t):return g.cif.as_string(b.find_value(t) or "''")
 a=dict(cell=[n('_cell_'+t) for t in ('length_a','length_b','length_c','angle_alpha','angle_beta','angle_gamma')],sg=s('_space_group_name_H-M_alt') or s('_symmetry_space_group_name_H-M'),formula=s('_chemical_formula_sum'),Z=n('_cell_formula_units_Z'),wavelength=n('_diffrn_radiation_wavelength'))
 if not all(np.isfinite(z) and z>0 for z in a['cell']+[a['Z'],a['wavelength']]):raise ValueError('incomplete_metadata')
 a['sg']=g.SpaceGroup(a['sg']).xhm()
 mode=re.search(r'(?im)^\s*HKLF[ \t]+([^\n\r]+)',s('_shelx_res_file'))
 if not mode or mode[1].split()[0]!='5':raise ValueError('hklf_convention')
 z=list(map(float,mode[1].split()));B=np.eye(3)
 if len(z)>2:B=np.array(z[2:11]).reshape(3,3)
 if not np.array_equal(B,np.rint(B))or abs(round(np.linalg.det(B)))!=1:raise ValueError('nonintegral_basis')
 a['basis']=B.astype(int).tolist()
 if len(z)>1 and z[1]!=1:raise ValueError('nonunit_scale')
 formula=re.sub(r'\s+','',a['formula'])
 parts=re.findall('([A-Z][a-z]?)([0-9.]*)',formula)
 if not parts or ''.join(e+v for e,v in parts)!=formula:raise ValueError('formula_format')
 counts=Counter()
 for e,v in parts:
  if e in ('H','D'):continue
  K=float(v or 1)*a['Z']
  if abs(round(K)-K)>1.e-5 or K<=0 or g.Element(e).name!=e:raise ValueError('nonintegral_cell')
  counts[e]+=int(round(K))
 a['counts']=dict(counts)
 return a,s('_shelx_hkl_file')
def rows5(raw):
 indices=[];domain=[];which=[];y=[];sig=[];cur=[];counts=Counter()
 terminated=False
 for n,line in enumerate(raw.splitlines(),1):
  if not line.strip():continue
  try:h=tuple(int(line[j:j+4]) for j in (0,4,8))
  except ValueError:
   if cur or not y:raise ValueError('malformed_index')
   if any(re.match(r'^\s*-?\d+\s+-?\d+\s+-?\d+\s+.*\d',t)for t in raw.splitlines()[n:]):raise ValueError('potential_unparsed_measurements')
   counts['trailing_text']+=1;break
  if not any(h):terminated=True;break
  try:f=float(line[12:20]);s=float(line[20:28]);d=int(line[28:32])
  except Exception:raise ValueError('malformed_measurement')
  if not (np.isfinite(f) and np.isfinite(s) and d):raise ValueError('nonfinite_or_zero_domain')
  cur.append((h,abs(d),f,s))
  if d<0:continue
  counts['observed']+=1
  if s<=0:counts['skipped']+=1;cur=[];continue
  if len({(q[2],q[3]) for q in cur})>1:counts['other_values']+=1
  if len({q[1] for q in cur})!=len(cur):counts['repeated_domain']+=1
  for h,tag,_,_ in cur:indices.append(h);domain.append(tag-1);which.append(len(y))
  sig.append(s);y.append(f);cur=[]
 if cur:raise ValueError('incomplete_group')
 if not domain:raise ValueError('no_positive_sigma')
 if sorted(set(domain))!=list(range(max(domain)+1)) or not 2<=max(domain)+1<=6:raise ValueError('component_ids')
 if len(y)==len(indices):raise ValueError('no_overlap')
 counts['zero_terminator']=int(terminated)
 return dict(raw_h=np.array(indices,int),component=np.array(domain,int),index=np.array(which,int),y=np.array(y),sig=np.array(sig)),dict(counts)
def symmetry(h,sg):
 rot=[np.array(o.rot)//o.DEN for o in sg.operations()]
 rt=np.unique(np.array(rot+[-r for r in rot]),axis=0);out=[]
 for a in np.array_split(h,max(1,len(h)//8000)):
  p=a@rt;out.append(p[(p@np.array([1000000,1000,1])).argmin(0),np.arange(len(a))])
 return np.vstack(out)
def incidence(meta,z):
 h=z['raw_h']@np.array(meta['basis'],int).T
 sg=g.SpaceGroup(meta['sg']);v=symmetry(h,sg)
 H,node=np.unique(v,axis=0,return_inverse=True);node=node.ravel()
 obs=z['index'];n=len(z['y']);m=len(H)
 graph=coo_matrix((np.ones(len(node),np.int8),(obs,node+n)),shape=(n+m,n+m)).tocsr()
 k,part=connected_components(graph,directed=False)
 group=part[:n];assert np.array_equal(group[obs],part[n:][node])
 if k<100:raise ValueError('fewer_than_100_components')
 sizes=np.bincount(group);rng=np.random.default_rng(1729)
 # Allocate intact components. Retain exceptionally large components for fitting.
 order=rng.permutation(k);order=order[np.argsort(-sizes[order],kind='stable')]
 need=np.array([.75,.15,.10])*n
 targets=need.copy();idx=np.zeros(k,int)
 for i in order:
  allow=np.where(need>=sizes[i])[0]
  if len(allow):
   p=need[allow]/need[allow].sum();j=int(rng.choice(allow,p=p))
  else:j=int(need.argmax())
  idx[i]=j;need[j]-=sizes[i]
 role=idx[group];nrole=np.bincount(role,minlength=3)
 if nrole.min()<10:raise ValueError('insufficient_independent_test')
 lengths=np.bincount(obs)
 meta.update(domains=1+int(z['component'].max()),n_work=int(nrole[0]),n_selection=int(nrole[1]))
 aux=dict(groups=k,largest_group=int(sizes.max()),nobs=n,n_hkl=m,n_contributions=len(obs),n_mixed=int(sum(lengths>1)),overlap=float(np.mean(lengths>1)),n_audit=int(nrole[2]),negative=int(sum(z['y']<0)),n_work=meta['n_work'],n_selection=meta['n_selection'],domains=meta['domains'],width=int(lengths.max()))
 def split(mask):
  keep=mask[obs];out=dict(h=v[keep],component=z['component'][keep],index=(np.cumsum(mask)-1)[obs[keep]],y=z['y'][mask],sig=z['sig'][mask],group=group[mask])
  if (role[mask]!=2).any():out['work']=role[mask]==0
  return out
 public=split(role!=2);audit=split(role==2)
 parts=[set(map(tuple,v[(role==j)[obs]]))for j in range(3)]
 assert all(parts[i].isdisjoint(parts[j]) for i in range(3)for j in range(i))
 return public,audit,aux
