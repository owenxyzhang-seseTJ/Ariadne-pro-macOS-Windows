"""Allow-listed, case-bound MCP bridge. Never resolves a path supplied by a model."""
import os,sys,json,re,traceback,datetime
from pathlib import Path
W=Path(__file__).resolve().parents[1]
stage=sys.argv[1];cases=sys.argv[2:]
assert all(re.fullmatch('B[0-9]{2}',k) for k in cases)
direc=W/'run';stamp=lambda:datetime.datetime.now(datetime.timezone.utc).isoformat()
if (W/'seed.json').exists():
 from second import Session,defs
else:
 from branches import Controller as Session,interface as defs
import fcntl
guard=(direc/("mcp_"+cases[0]+".guard")).open("a")
try:fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
except BlockingIOError:raise SystemExit("Another client already owns this case.")
assert len(cases)==1
session=Session(cases[0]);tools=defs(cases[0])
def record(path,obj,mode='a'):
 with path.open(mode) as f:print(json.dumps(obj,ensure_ascii=False,allow_nan=False),file=f,flush=True)
def dispatch(name,a):
 if name not in [t['name'] for t in tools]:raise ValueError('Unknown tool.')
 try:return session.do(name,a)
 finally:session.save()
def rpc(method,args):
 if method=='initialize':return dict(protocolVersion=args.get('protocolVersion','2024-11-05'),capabilities={'tools':{'listChanged':False}},serverInfo={'name':'ariadne-twins','version':'2.0.0'})
 if method=='tools/list':return dict(tools=tools)
 if method=='tools/call':
  name=args['name'];a=args.get('arguments',{});error=False
  try:r=dispatch(name,a)
  except Exception as ex:
   traceback.print_exc(file=sys.stderr);r={'error':str(ex)[:400]};error=True
  if a.get('case') in cases:
   record(direc/a['case']/'calls.jsonl',dict(utc=stamp(),stage=stage,name=name,arguments=a,result=r,isError=error))
  return dict(content=[dict(type='text',text=json.dumps(r,ensure_ascii=False,allow_nan=False))],isError=error)
 if method=='resources/list':return dict(resources=[])
 if method=='prompts/list':return dict(prompts=[])
 return {}
if __name__=='__main__':
 for ln in sys.stdin:
  o=json.loads(ln)
  if 'id' not in o:continue
  try:result=dict(result=rpc(o['method'],o.get('params',{})))
  except Exception as e:result=dict(error=dict(code=-32603,message=str(e)[:160]))
  print(json.dumps(dict(jsonrpc='2.0',id=o['id'],**result),ensure_ascii=False),flush=True)
