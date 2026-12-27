"""Indexed domain preparations and sealed projection scoring."""
import sys,os,re,math
from pathlib import Path
import numpy as np
import gemmi as g
import json
def store(p,obj):
 p.write_text(json.dumps(obj,indent=1,ensure_ascii=False,allow_nan=False,default=lambda t:t.tolist())+'\n')
def read(p):return json.loads(p.read_text())
def prepare(meta,raw,k,d,counts):
 sys.path.insert(0,str(Path(__file__).resolve().parent/'indexed'))
 from parse5 import incidence,rows5
 from mixture import load_mixture
 if len(meta['cell'])!=6 or not all(np.isfinite(x)and x>0 for x in [*meta['cell'],meta['Z'],meta['wavelength']]):raise ValueError('Invalid cell, wavelength or formula units.')
 vol=g.UnitCell(*meta['cell']).volume
 if not np.isfinite(vol) or vol<=0:raise ValueError('Invalid volume.')
 if not meta['formula'] or not re.fullmatch(r'[A-Za-z0-9. ]+',meta['formula']):raise ValueError('An explicit sum formula is required.')
 B=np.array(meta.get('basis',np.eye(3)),float)
 if B.shape!=(3,3) or not np.array_equal(B,np.rint(B)) or abs(round(np.linalg.det(B)))!=1:raise ValueError('Require an integral unimodular basis.')
 a={t:meta[t]for t in ('formula','cell','wavelength','Z')}
 a.update(id=k,counts=counts,basis=B.astype(int).tolist(),sg=g.SpaceGroup(meta['sg']).xhm())
 # Use the signed component column of each HKLF 5 record. A whitespace-delimited file is also accepted.
 lines=[]
 for linenum,t in enumerate(raw.splitlines(),1):
  if not t.strip() or t.lstrip().startswith(('!','#')):continue
  try:
   h=tuple(int(t[i:i+4])for i in (0,4,8))
   if not any(h):break
   y,esd,domain=float(t[12:20]),float(t[20:28]),int(t[28:32])
   if len(t.split())==6 and t[32:].strip():raise ValueError
   lines.append(t[:32])
  except ValueError:
   a0=t.split()
   if len(a0)<3:raise ValueError('Invalid row '+str(linenum))
   h=tuple(map(int,a0[:3]))
   if not any(h):break
   if len(a0)!=6:raise ValueError('Require h k l I sigma component at row '+str(linenum))
   line=''.join(f'{v:4d}' for v in h)+f'{a0[3]:>8}{a0[4]:>8}{int(a0[5]):4d}'
   if len(line)!=32:raise ValueError('Use HKLF 5 field widths 4 4 4 8 8 4 for row '+str(linenum))
   lines.append(line)
 z,stats=rows5('\n'.join(lines));public,held,aux=incidence(a,z)
 local=d/'study'/k;local.mkdir(parents=True);(d/'diagnostics').mkdir()
 store(local/'input.json',a)
 np.savez_compressed(local/'measured.npz',**public);np.savez_compressed(d/'private/audit.npz',**held)
 _,r,s=load_mixture(k,d)
 diag=r.diagnostics(r.initial());diag['minimum_isolated']=max(60,5*math.ceil(sum(counts.values())/len(r.sg.operations())))
 store(d/'diagnostics'/(k+'.json'),diag)
 summary=dict(case=k,hklf=5,work=r.n,selection=s.n,audit=len(held['y']),split_seed=1729,crossings=0,parse=stats,**aux)
 store(d/'manifest.json',summary)
 return summary
def score(d,k,r,out,z,stats):
 sys.path.insert(0,str(d/'code'))
 from mixture import load_mixture,Mixed
 from jointfit import summarize,amp,metric_from,inventory,read_structure
 meta,w,v=load_mixture(k,d)
 model=read_structure(r/'final.json')
 if read(r/'final.json')!=read(r/'exports'/(z['candidate']+'.json')):raise ValueError('Frozen model changed.')
 if inventory(model)!=meta['counts']:raise ValueError('Element inventory mismatch.')
 with np.load(d/'private/audit.npz')as q:h=Mixed(meta,q,np.ones(len(q['y']),bool))
 for a,b in [(w,v),(w,h),(v,h)]:
  if not set(a.group).isdisjoint(b.group) or not set(map(tuple,a.h)).isdisjoint(map(tuple,b.h)):raise ValueError('Overlap across reflection subsets.')
 if [w.n,v.n,h.n]!=[stats[t] for t in ('work','selection','audit')]:raise ValueError('Reflection counts differ.')
 t=z['model'];f=t['fractions'];vals=summarize(model,w,v,f)
 if any(abs(vals[l]-t[l])>1.e-6 for l in ('work','work_R1','sel','sel_R1','s_F')):raise ValueError('Locked fit changed.')
 pred=amp(model,h,f)*t['s_F'];rec=metric_from(pred,h.y,1.)
 out.update(candidate_file='run/'+k+'/final.cif',domain_fractions=f,work_incidence_rank=w.rank,identical_domain_columns=w.tied,independent_sites=len(model.atoms),cell_counts=dict(inventory(model)),work_R1=vals['work_R1'],work_L2=vals['work'],selection_R1=vals['sel_R1'],selection_L2=vals['sel'],scale_work=vals['s_F'],audit_R1=rec['R1'],audit_L2=rec['L2'],audit_orbits=len(set(h.group)),bounded_U=vals['U_bounds'])
 np.savetxt(d/'audit_reflections.csv',np.column_stack((np.arange(h.n),h.y,h.s,h.group,h.size,h.fo,pred)),header='observation,I,sigma,group,contributions,Fobs,Fcalc_scaled',comments='',delimiter=',',fmt=['%d','%.10g','%.10g','%d','%d','%.10g','%.10g'])
 np.savetxt(d/'audit_contributions.csv',np.column_stack((h.i,h.tag+1,h.h[h.j])),header='observation,component,h,k,l',comments='',delimiter=',',fmt='%d')
