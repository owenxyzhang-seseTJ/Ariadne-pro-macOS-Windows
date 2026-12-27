"""Isolated official Kimi Code CLI session. Only this study's MCP tools are enabled."""
from pathlib import Path
import json,os,sys,tomllib,subprocess,tempfile,shutil,datetime,re,threading
W=Path(__file__).resolve().parents[1]
cli=Path(os.environ.get('KIMI_BINARY',str(W/'runtime/node_modules/.bin/kimi')))
if not cli.is_file():cli=W.parent/'runtime/node_modules/.bin/kimi'
if not cli.is_file():raise SystemExit('Install the Kimi Code CLI 2.11.0 or set KIMI_BINARY')
stage=sys.argv[1];cases=sys.argv[2:]
assert stage=='live' and len(cases)==1 and re.fullmatch('B[0-9]{2}',cases[0])
cfg=tomllib.loads((Path.home()/'.kimi-code/config.toml').read_text())
alias=os.environ.get('KIMI_ROUTE','magpie/kimi/kimi-k3.1-pro')
if alias not in ['magpie/kimi/kimi-k3.1-pro','magpie/agi-tongji-edu/Kimi-K3.1-Pro','magpie/workbuddy/kimi-k3.1-pro','magpie/workbuddy/kimi-k3.2-flash']:raise ValueError('Unrecognized interface')
p=cfg['providers']['magpie'];model=cfg['models'][alias]
assert p['type']=='kimi' and p['base_url'].startswith('http://127.0.0.1:') and model['model']==alias.split('/',1)[1]
key=p.get('api_key') or os.environ.get(p.get('api_key_env',''))
if not key:raise SystemExit('Magpie credential unavailable')
prompt=(W/'code'/(stage+'.txt')).read_text().strip()+' '+', '.join(cases)
def clean(x):
 return str(x).replace(key,'[redacted]')[:1200]
def parse(o):
 if not isinstance(o,dict):return {}
 event={k:clean(o[k]) for k in ['type','version','error_name','error_message','failed_attempt','max_attempts','kind','subtype','name','event','session_id','sessionId','model','modelId','model_id','stop_reason','finish_reason','is_error','code'] if k in o and isinstance(o[k],(str,int,bool))}
 for k,v in o.items():
  if k in ('error','message') and isinstance(v,str) and ('error' in str(o.get('type','')).lower() or k=='error'):event[k]=clean(v)
  if k in ('message','data','payload','params','info','result') and isinstance(v,dict):event[k]=parse(v)
 return event
now=lambda:datetime.datetime.now(datetime.timezone.utc).isoformat()
with tempfile.TemporaryDirectory(prefix='crys-kc-') as tmp:
 q=Path(tmp);home=q/'home';work=q/'experiment';skills=q/'skills'
 for f in (home,work,skills):f.mkdir(mode=0o700)
 config=f'''default_model = "{alias}"
[thinking]
enabled = true
effort = "high"
[tools]
enabled = ["mcp__ariadne__*"]
[providers.magpie]
type = "kimi"
base_url = "{p["base_url"]}"
api_key_env = "CRYS_LOCAL_PROVIDER"
[models."{alias}"]
provider = "magpie"
model = "{model['model']}"
max_context_size = 131072
max_output_size = 16384
capabilities = ["thinking","tool_use"]
support_efforts = ["low","high","max"]
default_effort = "high"
'''
 (home/'config.toml').write_text(config)
 tools=dict(command=sys.executable,args=[str(W/'code/mcp.py'),stage,*cases],transport='stdio',cwd=str(work),enabled=True,deferred=False,toolTimeoutMs=2400000,env=dict(PYTHONPATH=os.environ['PYTHONPATH'],ARIADNE_CPU_THREADS='1',OMP_NUM_THREADS='1',OMP_WAIT_POLICY='PASSIVE',OPENBLAS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1'))
 (home/'mcp.json').write_text(json.dumps({'mcpServers':{'ariadne':tools}}))
 env=dict(PATH=os.environ['PATH'],HOME=str(q),KIMI_CODE_HOME=str(home),KIMI_CODE_NO_AUTO_UPDATE='1',KIMI_CODE_MODEL_CATALOG_REFRESH_ON_START='0',KIMI_CODE_INFINITE_RETRY='0',CRYS_LOCAL_PROVIDER=key,LANG='en_US.UTF-8',TMPDIR=str(q),NO_COLOR='1',NO_PROXY='127.0.0.1,localhost')
 cmd=[str(cli),'--skills-dir',str(skills),'--agent-file',str(W/'code/agent.md'),'--model',alias,'--output-format','stream-json','--prompt','--stdin']
 log=W/'logs'/(stage+'_'+'_'.join(cases)+'.jsonl')
 with log.open('a') as out:
  def emit(d):
   print(json.dumps(d,ensure_ascii=False),file=out,flush=True)
  emit(dict(start=now(),cli='@moonshot-ai/kimi-code 2.11.0',alias=alias,model_requested=model['model'],effort='high',tools=['mcp__ariadne__*'],prompt=prompt))
  proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,cwd=work,env=env,text=True)
  proc.stdin.write(prompt);proc.stdin.close()
  def errors():
   for l in proc.stderr:
    if 'reasoning' not in l.lower() and 'thinking' not in l.lower():emit(dict(stderr=clean(l)))
  th=threading.Thread(target=errors,daemon=True);th.start()
  seen=set()
  for ln in proc.stdout:
   try:d=json.loads(ln)
   except ValueError:
    if len(ln)<300:emit(dict(nonjson=clean(ln)))
    continue
   ev=parse(d)
   if not ev:continue
   typ=ev.get('type','?')
   if typ not in seen:ev['keys']=list(d);seen.add(typ)
   if any(t in typ.lower() for t in ['thinking','reasoning','delta']) and 'keys' not in ev:continue
   if typ in ('result','error','failed','system') and isinstance(d.get('result'),str):ev['result']=clean(d['result'])
   emit(ev)
   if ev.get('error_name') in ('rate_limit','authentication_error','permission_denied') and ev.get('failed_attempt') in ('1','2'):
    emit(dict(incomplete='provider unavailable'))
    proc.terminate()
    break
  code=proc.wait();th.join()
  emit(dict(exit=code,finish=now()))
  print(stage,cases,code,flush=True)
  if code:
   for f in (home/'logs').glob('*.log'):
    for s in f.read_text(errors='replace').splitlines()[-30:]:
     if 'error' in s.lower() and not any(q in s.lower() for q in ['authorization','reasoning','token','prompt','requestbody','thinking','apikey','api_key']):emit(dict(error=clean(s)[:300]))
  sys.exit(code)
