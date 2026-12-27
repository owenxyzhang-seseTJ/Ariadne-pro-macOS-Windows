"""Create a private experiment per invocation and expose only case-bound tools."""
from pathlib import Path
from collections import Counter
import argparse,os,sys,shutil,re,subprocess,json,tempfile,tomllib,platform
import numpy as np,gemmi as g
from ariadne_xtal import Cell,Reflections
from ariadne_xtal.autonomy import evidence_partition
ROOT=Path(__file__).resolve().parent
def store(p,obj):
 p.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def load(p):return json.loads(p.read_text())
def identifier(s):
 if not re.fullmatch('B[0-9]{2}',s):raise ValueError('The identifier must have the form B01.')
 return s
def from_cif(path,block=None):
 cf=g.cif.read_file(str(path))
 if not block and len(cf)!=1:raise ValueError('Multiple data blocks. Choose one with --block.')
 b=cf[block] if block else cf.sole_block()
 def number(n):return float(g.cif.as_number(b.find_value(n) or '?'))
 def string(n):return g.cif.as_string(b.find_value(n) or "''")
 a=dict(cell=[number('_cell_'+v)for v in ('length_a','length_b','length_c','angle_alpha','angle_beta','angle_gamma')],sg=string('_space_group_name_H-M_alt') or string('_symmetry_space_group_name_H-M'),formula=string('_chemical_formula_sum'),Z=number('_cell_formula_units_Z'),wavelength=number('_diffrn_radiation_wavelength'))
 data=string('_shelx_hkl_file')
 if not data:raise ValueError('Embedded HKLF 4 or 5 observations not found. Supply measured HKL and a metadata JSON.')
 # Read the file convention and the index basis. Never use site, twin or BASF fields.
 line=re.search(r'(?im)^\s*HKLF[ \t]+([^\n\r]+)',string('_shelx_res_file'))
 if line:
  items=line[1].split()
  a['hklf']=int(float(items[0]))
  if a['hklf'] not in (4,5) or (len(items)>1 and float(items[1])!=1.):raise ValueError('Require HKLF 4 or 5 with unit input scale.')
  if len(items)>=11:a['basis']=np.array(items[2:11],float).reshape(3,3).tolist()
 return a,data
def read_data(src):
 out=[]
 for linenum,line in enumerate(src.splitlines(),1):
  if not line.strip() or line.lstrip().startswith(('!','#')):continue
  try:
   if len(line)<28:raise ValueError
   h,k,l=(int(line[i:i+4]) for i in (0,4,8));val,esd=float(line[12:20]),float(line[20:28])
  except ValueError:
   fields=line.split()
   try:
    h,k,l=map(int,fields[:3]);val,esd=map(float,fields[3:5])
   except ValueError:raise ValueError('Cannot read reflection row '+str(linenum))
  if not any((h,k,l)):break
  if not (np.isfinite(val) and np.isfinite(esd)):raise ValueError('Non-finite intensity or uncertainty in row '+str(linenum))
  if esd>0:out.append((h,k,l,val,esd))
 if not out:raise ValueError('No observations with positive standard uncertainties.')
 return np.array(out)
def formula_counts(a):
 counts=Counter()
 if 'counts' in a:
  for key,v in a['counts'].items():
   if key not in ('H','D'):
    if not isinstance(v,(int,float)) or not np.isfinite(v) or v<=0 or int(v)!=v:raise ValueError('Integer counts are required.')
    counts[key]+=int(v)
 else:
  f=re.sub(r'\s+','',a['formula']);parts=re.findall('([A-Z][a-z]?)([.0-9]*)',f)
  if not parts or ''.join(e+n for e,n in parts)!=f:raise ValueError('Supply an explicit flat sum formula or whole-cell non-H counts.')
  for e,v in parts:
   if e in ['H','D']:continue
   n=a['Z']*float(v or 1)
   if abs(round(n)-n)>1.e-5 or n<=0:raise ValueError('Fractional cell content. Supply integral cell counts.')
   counts[e]+=round(n)
 if not counts or any(not g.Element(x).atomic_number or g.Element(x).name!=x for x in counts):raise ValueError('Invalid element inventory.')
 return dict(counts)
def ingest(a,raw,k,d):
 if not all(np.isfinite(v) and v>0 for v in list(a['cell'])+[a['wavelength'],a['Z']]):raise ValueError('Please provide positive cell, wavelength and Z.')
 c=Cell(*a['cell']);gc=g.UnitCell(*a['cell']);sg=g.SpaceGroup(a['sg'])
 if gc.volume<=0:raise ValueError('Cell volume must be positive.')
 if not isinstance(a['formula'],str) or not a['formula'] or not re.fullmatch(r'[A-Za-z0-9. ]+',a['formula']):raise ValueError('Supply an explicit sum formula.')
 counts=formula_counts(a)
 rot=[np.array(o.rot)//o.DEN for o in sg.operations()]
 rt=np.unique(np.array(rot+[-r for r in rot]),axis=0)
 laws=[];G=c.reciprocal.T@c.reciprocal
 def canon(h):
  b=h@rt
  return b[(b@np.array([1000000,1000,1])).argmin(0),np.arange(len(h))]
 for op in g.find_twin_laws(gc,sg,1.5,True):
  T=np.array([op.apply_to_hkl(list(x))for x in np.eye(3,dtype=int)]).T
  if not any(np.array_equal(T@T,r.T)for r in rt):continue
  if any(np.array_equal(T,r.T@np.array(t['T']))for t in laws for r in rt):continue
  if not all(any(np.array_equal(T@u.T,r.T@T)for r in rt)for u in rt):
   raise ValueError('A trial operation does not preserve Laue equivalence. Retain unmerged data for a subgroup analysis.')
  laws.append(dict(id='L'+str(len(laws)+1),T=T.tolist(),metric_error=float(abs(T.T@G@T-G).max()/abs(G).max())))
 if not laws:raise ValueError('No non-Laue integral two-domain law at 1.5 degrees in the supplied setting.')
 if len(laws)>3:raise ValueError('More than three independent twin laws. A manual law survey is required for this interface.')
 obs=read_data(raw);B=np.array(a.get('basis',np.eye(3)),float)
 if B.shape!=(3,3) or not np.array_equal(B,np.rint(B)) or abs(round(np.linalg.det(B)))!=1:raise ValueError('Basis must be an integral unimodular 3 by 3 matrix.')
 h=obs[:,:3].astype(int)@B.astype(int).T
 H,iv=np.unique(canon(h),axis=0,return_inverse=True);iv=iv.ravel()
 w=1/obs[:,4]**2;sumw=np.bincount(iv,w);y=np.bincount(iv,w*obs[:,3])/sumw;s=sumw**-.5
 ev=evidence_partition(Reflections(H,y,s),rotations=rot+[np.array(t['T']).T for t in laws],seed=1729,close_rotations=True)
 role=ev['roles'];kept=role!='audit'
 if not all((role==t).any() for t in ('work','selection','audit')):raise ValueError('Need enough independent orbits for three splits.')
 lookup={tuple(p):v for p,v in zip(H,role)}
 for law in laws:
  for name,u in zip(role,canon(H@np.array(law['T']).T)):
   if tuple(u) in lookup and lookup[tuple(u)]!=name:raise ValueError('Twin partners cannot cross partitions.')
 meta=dict(id=k,cell=a['cell'],sg=sg.xhm(),formula=a['formula'],Z=a['Z'],counts=counts,wavelength=a['wavelength'],laws=laws,n_work=int(sum(role=='work')),n_selection=int(sum(role=='selection')))
 s0=d/'study'/k;s0.mkdir(parents=True)
 store(s0/'input.json',meta)
 for use,t in [(kept,s0/'measured.npz'),(~kept,d/'private'/'audit.npz')]:
  args=dict(h=H[use],y=y[use],sig=s[use],group=ev['component_ids'][use])
  if t.name=='measured.npz':args['work']=role[use]=='work'
  np.savez_compressed(t,**args)
 obj=dict(case=k,input_rows=len(h),negative_raw=int(sum(obs[:,3]<0)),unique=len(H),work=meta['n_work'],selection=meta['n_selection'],audit=int((~kept).sum()),law_count=len(laws),split_seed=1729,crossings=0)
 store(d/'manifest.json',obj);return obj
def create(d,a):
 if d.exists():raise FileExistsError('Use a new experiment path. Original preserved.')
 if a.cif:
  if a.hkl or a.meta:raise ValueError('Use either CIF or HKL with metadata.')
  meta,raw=from_cif(a.cif,a.block)
 else:
  if not a.hkl or not a.meta:raise ValueError('Provide --hkl and --meta.')
  meta,raw=load(a.meta),a.hkl.read_text()
 d.parent.mkdir(parents=True,exist_ok=True)
 with tempfile.TemporaryDirectory(dir=d.parent) as temp:
  temp=Path(temp)/'work';temp.mkdir(mode=0o700)
  for name in ['run','logs','private']:(temp/name).mkdir()
  fmt=int(a.hklf or meta.get('hklf',4))
  if fmt not in (4,5) or 'hklf' in meta and int(meta['hklf'])!=fmt:raise ValueError('Conflicting or unsupported HKLF convention.')
  if fmt==5:
   from hkl5 import prepare
   info=prepare(meta,raw,identifier(a.case),temp,formula_counts(meta))
  else:info=ingest(meta,raw,identifier(a.case),temp)
  shutil.copytree(ROOT/('indexed' if fmt==5 else 'code'),temp/'code',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
  temp.rename(d)
 print(json.dumps(info))
def doctor():
 import ariadne_xtal, scipy, networkx, threadpoolctl
 from ariadne_xtal import _intensity_cpp
 cli=os.environ.get('KIMI_BINARY','')
 cfg=Path.home()/'.kimi-code/config.toml'
 models=[];configured=False
 if cfg.exists():
  x=tomllib.loads(cfg.read_text());p=x.get('providers',{}).get('magpie',{})
  configured=p.get('type')=='kimi' and p.get('base_url','').startswith('http://127.0.0.1:') and bool(p.get('api_key') or os.environ.get(p.get('api_key_env','')))
  models=sorted(t for t in x.get('models',{}) if t in ROUTES)
 v=None
 if cli and Path(cli).is_file() and os.access(cli,os.X_OK):
  t=subprocess.run([cli,'--version'],capture_output=True,text=True,env=dict(os.environ,KIMI_CODE_NO_AUTO_UPDATE='1',KIMI_CODE_MODEL_CATALOG_REFRESH_ON_START='0'),timeout=25)
  v=t.stdout.strip()[:80] if t.returncode==0 else 'unavailable'
 print(json.dumps(dict(version='2.2',ariadne_xtal=ariadne_xtal.__version__,native=Path(_intensity_cpp.__file__).name,python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,gemmi=g.__version__,networkx=networkx.__version__,threadpoolctl=threadpoolctl.__version__,kimi_code=v,magpie_configured=configured,routes=models),indent=2))
ROUTES=['magpie/kimi/kimi-k3.1-pro','magpie/agi-tongji-edu/Kimi-K3.1-Pro','magpie/workbuddy/kimi-k3.1-pro','magpie/workbuddy/kimi-k3.2-flash']
def check_job(d):
 p=d/'manifest.json'
 if not p.is_file():raise ValueError('Supply the directory created with prepare.')
 k=identifier(load(p)['case'])
 if not (d/'study'/k/'input.json').is_file():raise ValueError('Input not found.')
 return k,d/'run'/k
def jobenv(d):return dict(PYTHONPATH=str(d/'code')+os.pathsep+str(ROOT/'native'),ARIADNE_CPU_THREADS='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1',OMP_WAIT_POLICY='PASSIVE',PYTHONDONTWRITEBYTECODE='1')
def state_info(d,k,r):
 info=load(r/'state.json') if (r/'state.json').is_file() else {}
 a=load(r/'lock.json') if (r/'lock.json').is_file() else {}
 lines=(r/'calls.jsonl').read_text().splitlines() if (r/'calls.jsonl').exists() else []
 return dict(case=k,status=a.get('status','open'),decision=a.get('candidate'),calls=info.get('calls',0),actions=[json.loads(t)['name'] for t in lines],searches=[z.get('strategy',z.get('branch')) for z in info.get('search',[])],candidates=len(info.get('candidates',{})),evidence=a.get('evidence'))
def audit(d,k,r):
 import csv
 if not (r/'lock.json').exists():raise ValueError('Audit is available after finish.')
 out=state_info(d,k,r);z=load(r/'lock.json')
 if z['case']!=k:raise ValueError('Case mismatch.')
 stats=load(d/'manifest.json');out.update(split=stats,decision_utc=z['utc'])
 if z['candidate']!='NONE' and stats.get('hklf')==5:
  from hkl5 import score
  score(d,k,r,out,z,stats)
 elif z['candidate']!='NONE':
  sys.path.insert(0,str(d/'code'))
  import screen,physics
  meta,c,sg,work,sel=screen.load(k)
  m=physics.read_structure(r/'final.json');ident=z['candidate']
  if load(r/'final.json')!=load(r/'exports'/(ident+'.json')):raise ValueError('Final model and locked candidate differ.')
  if physics.inventory(m)!=meta['counts']:raise ValueError('Whole-cell element inventory mismatch.')
  t=z['model'];T=np.asarray(z['T'],int);al=t['alpha']
  if T.tolist()!=next(q['T'] for q in meta['laws'] if q['id']==t['law']):raise ValueError('Inconsistent twin operation.')
  a=np.load(d/'private/audit.npz');b=np.load(d/'study'/k/'measured.npz')
  one=set(b['group'][b['work']]);two=set(b['group'][~b['work']]);three=set(a['group'])
  if one&two or one&three or two&three:raise ValueError('Partition overlap.')
  if [len(work),len(sel),len(a['y'])]!=[stats[t] for t in ['work','selection','audit']]:raise ValueError('Observation count mismatch.')
  f=physics.metrics(m,work,sel,T,al)
  if any(abs(f[x]-t[x])>1e-6 for x in ['work','work_R1','sel','sel_R1','s_F']):raise ValueError('Score and frozen model disagree.')
  pred=physics.amps(m,a['h'],T,al)
  score=physics.metric_from(pred,a['y'],f['s_F'])
  out.update(candidate_file='run/'+k+'/final.cif',operation=T.tolist(),fraction_minor=min(al,1.-al),cell_counts=dict(physics.inventory(m)),independent_sites=len(m.atoms),work_R1=f['work_R1'],work_L2=f['work'],selection_R1=f['sel_R1'],selection_L2=f['sel'],scale_work=f['s_F'],audit_R1=score['R1'],audit_L2=score['L2'],audit_orbits=len(three),bounded_U=f['U_bounds'])
  np.savetxt(d/'audit_reflections.csv',np.column_stack((a['h'],a['y'],a['sig'],a['group'],np.sqrt(a['y'].clip(0)),pred*f['s_F'])),header='h,k,l,I,sigma,orbit,Fobs,Fcalc_scaled',comments='',delimiter=',',fmt=['%d']*3+['%.10g','%.10g','%d','%.10g','%.10g'])
 with open(d/'actions.csv','w',newline='') as fh:
  f=csv.writer(fh);f.writerow(['step','tool','error','target','strategy','evidence','arguments'])
  for i,line in enumerate((r/'calls.jsonl').read_text().splitlines(),1):
   item=json.loads(line);a=item['arguments']
   f.writerow([i,item['name'],int(item['isError']),a.get('candidate',a.get('trial','')),a.get('strategy',a.get('branch','')),a.get('evidence',''),json.dumps(a,ensure_ascii=False)])
 store(d/'audit.json',out)
 return out
def review(d,k,r,out):
 if out.exists():raise ValueError('Choose an unused folder for the independent decision.')
 if load(d/'manifest.json').get('hklf')!=5 or not (r/'lock.json').is_file():raise ValueError('Review requires an indexed job with a frozen result.')
 lock=load(r/'lock.json')
 if lock.get('status')!='candidate' or lock['case']!=k:raise ValueError('Only a submitted candidate can enter independent assignment review.')
 if load(r/'final.json')!=load(r/'exports'/(lock['candidate']+'.json')):raise ValueError('Frozen candidate changed.')
 out.parent.mkdir(parents=True,exist_ok=True)
 with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
  q=Path(tmp)/'work';q.mkdir(mode=0o700)
  for nm in ['logs','run','private','diagnostics']:(q/nm).mkdir()
  shutil.copytree(ROOT/'indexed',q/'code',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
  shutil.copyfile(q/'code/review_prompt.txt',q/'code/live.txt')
  (q/'study'/k).mkdir(parents=True)
  for rel in ['manifest.json','private/audit.npz','diagnostics/'+k+'.json','study/'+k+'/input.json','study/'+k+'/measured.npz']:shutil.copyfile(d/rel,q/rel)
  shutil.copyfile(r/'final.json',q/'seed_structure.json');store(q/'seed.json',dict(fractions=lock['model']['fractions']))
  subprocess.run([sys.executable,str(q/'code/init_review.py'),k],env=dict(os.environ,**jobenv(q)),check=True)
  q.rename(out)
 print('Prepared independent review',out)
def main():
 parser=argparse.ArgumentParser(description='Ariadne Pro • autonomous twin structure experiments')
 commands=parser.add_subparsers(dest='cmd',required=True)
 commands.add_parser('doctor')
 p=commands.add_parser('prepare')
 p.add_argument('--case',default='B01',type=identifier)
 p.add_argument('--hklf',type=int,choices=[4,5])
 p.add_argument('--out',required=True,type=Path)
 p.add_argument('--cif',type=Path);p.add_argument('--block');p.add_argument('--hkl',type=Path);p.add_argument('--meta',type=Path)
 rev=commands.add_parser('review');rev.add_argument('job',type=Path);rev.add_argument('--out',type=Path,required=True)
 for name in ['config','mcp','run','status','audit','prompt']:
  sub=commands.add_parser(name);sub.add_argument('job',type=Path)
  if name=='run':sub.add_argument('--route',choices=ROUTES,default=os.environ.get('KIMI_ROUTE',ROUTES[0]))
 a=parser.parse_args()
 if a.cmd=='doctor':return doctor()
 if a.cmd=='prepare':return create(a.out.expanduser().resolve(),a)
 d=a.job.expanduser().resolve();k,r=check_job(d)
 if a.cmd=='review':return review(d,k,r,a.out.expanduser().resolve())
 if a.cmd=='status':return print(json.dumps(state_info(d,k,r),indent=2,ensure_ascii=False))
 if a.cmd=='audit':return print(json.dumps(audit(d,k,r),indent=2,ensure_ascii=False))
 if a.cmd=='prompt':return print((d/'code/live.txt').read_text().strip()+' '+k)
 if a.cmd=='config':
  return print(json.dumps(dict(mcpServers={'ariadne':dict(command=str(ROOT/'ariadne-twin'),args=['mcp',str(d)],transport='stdio',enabled=True,deferred=False,toolTimeoutMs=2400000)}),indent=2))
 if (r/'lock.json').exists():raise ValueError('Final decision already frozen. Use status or audit.')
 env=dict(os.environ,**jobenv(d))
 if a.cmd=='mcp':
  os.execve(sys.executable,[sys.executable,str(d/'code/mcp.py'),'live',k],env)
 import fcntl
 with (d/'run/session.guard').open('a') as guard:
  try:fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError:raise ValueError('There is already an active session for this case.')
  cfg=Path.home()/'.kimi-code/config.toml'
  if not cfg.exists() or a.route not in tomllib.loads(cfg.read_text()).get('models',{}):raise ValueError('Select an available local Magpie route listed by doctor, or use config and prompt with a separate MCP client.')
  env['KIMI_ROUTE']=a.route
  state='continuation' if (r/'state.json').exists() else 'new'
  print('Starting',state,'Kimi Code experiment',k,a.route,flush=True)
  proc=subprocess.run([sys.executable,str(d/'code/kimi.py'),'live',k],env=env,cwd=d)
  if not (r/'lock.json').exists():raise ValueError('Session ended without a final decision. See logs. Reopen the same job with run to continue from the scientific state.')
  print(json.dumps(state_info(d,k,r),indent=2,ensure_ascii=False))
  if proc.returncode:print('The client exited after the decision was stored.',file=sys.stderr)
if __name__=='__main__':
 try:main()
 except (ValueError,KeyError,RuntimeError,OSError,StopIteration) as e:sys.exit('Ariadne Pro: '+str(e))
