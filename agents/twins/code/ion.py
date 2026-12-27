"""Act on an agent-selected ion. Search its entire Wyckoff orbit at fixed composition."""
from orbit import *
from review import rows,neighbours
def search(k):
 d,meta,c,sg,r,s,a,T=order(k)
 action=json.loads((d/'decision.json').read_text());assert action['route']=='isolated_ion'
 src=json.loads((d/'problem.json').read_text())[0];m=read_structure(d/'models'/(src['tag']+'.json'))
 i=action['ion_site']-1;assert i>=0
 el=m.atoms[i].element;mult=mults(m)[i];min_d=action['distance']
 assert min_d>0
 pts=mesh(c,list(sg.operations()),72)[mult]/72
 xyz=np.vstack([orbit(t.frac,m.operations) for j,t in enumerate(m.atoms) if j!=i])
 candidates=[]
 for x in pts:
  v=x[0]-xyz;v-=np.rint(v)
  if np.min(np.linalg.norm(v@c.matrix.T,axis=1))<min_d:continue
  m.atoms[i].frac=x[0];m.atoms[i].u_iso=.032
  z=metric_from(amps(m,r.hkl,T,action['minor']),r.intensity)
  candidates.append((z['L2'],x[0]))
 candidates.sort(key=lambda z:z[0])
 print('grid accepted',len(candidates),flush=True)
 done=[]
 for _,x in candidates:
  if len(done)>=8:break
  if done and np.min(np.linalg.norm(c.minimum_image(x-done)@c.matrix.T,axis=1))<.45:continue
  done.append(x);m.atoms[i].frac=x
  model,al,_=fit(m,r,T,action['minor'],steps=18)
  sep=neighbours(model)[i][0][1]
  print('ion',i+1,el,round(sep,4),round(model.atoms[i].u_iso,4),flush=True)
  if sep>=min_d-.08 and inventory(model)==meta['counts']:save(d/'models','ion'+str(len(done)),model,r,s,T,al)
if __name__=='__main__':search(sys.argv[1])
