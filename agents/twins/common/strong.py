"""Autonomous substructure expansion and site repair ordered by Kimi Code."""
from orbit import *
from review import rows,geom,neighbours
def progress(k):
 d,meta,c,sg,r,s,cmd,T=order(k); folder=d/'models';act=json.loads((d/'decision.json').read_text());assert act['route']=='substructure'
 heavy={act['center'],act['ligand']};al=act['minor'];counts=meta['counts']
 pool=rows(d)
 for j,u in enumerate(pool[:3]):
  m=read_structure(folder/(u['tag']+'.json'))
  m.atoms=[t for t in m.atoms if t.element in heavy];number(m)
  m,aa,_=fit(m,r,T,al,10,mode='grow')
  print('heavy',u['tag'],inventory(m),metrics(m,r,s,T,aa),flush=True)
  if j and metrics(m,r,s,T,aa)['work']>.46:continue
  for variant in range(3):
   m2,al2=grow(copy.deepcopy(m),r,T,aa,counts,style=variant)
   if inventory(m2)!=counts:continue
   w,m2,al2=recycle(m2,r,T,al2,counts,steps=5)
   print('growth',geom(m2),flush=True)
   z=save(folder,'core%dv%d'%(j,variant),m2,r,s,T,al2)
   if z['sel']<.12 and geom(m2)['shortest_A']>1.0 and not z['U_high']:break
 src=read_structure(folder/(pool[0]['tag']+'.json'));al=pool[0]['alpha']
 nb=neighbours(src)
 rm=set()
 for i,lst in enumerate(nb):
  for j,dist in lst:
   if dist>.93:break
   weak=max((i,j),key=lambda x:(-Z(src.atoms[x].element),src.atoms[x].u_iso));rm.add(weak)
 print('remove weak close contacts',[i+1 for i in rm],flush=True)
 if not rm:return
 src.atoms=[t for i,t in enumerate(src.atoms) if i not in rm];number(src)
 src,al,_=fit(src,r,T,al,10)
 pts,w=map_peaks(src,r,T,al)
 for skip in range(4):
  q=copy.deepcopy(src);add(q,counts,pts,limit=len(rm),skip=skip,minsep=1.1,sp=False)
  if inventory(q)!=counts:continue
  v,q,aa=recycle(q,r,T,al,counts,steps=3)
  print('repair',geom(q),flush=True);z=save(folder,'patch%d'%skip,q,r,s,T,aa)
  if z['sel']<.11 and not z['U_high'] and geom(q)['shortest_A']>1.0:break
if __name__=='__main__':progress(sys.argv[1])
