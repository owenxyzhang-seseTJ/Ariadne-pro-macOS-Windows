from pathlib import Path
import json,numpy as np,gemmi as g
from ariadne_xtal import Cell,Reflections
W=Path(__file__).resolve().parents[1]
def load(k):
 j=W/'study'/k
 meta=json.loads((j/'input.json').read_text())
 a=np.load(j/'measured.npz');r=Reflections(a['h'],a['y'],a['sig']);mask=a['work']
 return meta,Cell(*meta['cell']),g.SpaceGroup(meta['sg']),r.subset(mask),r.subset(~mask)
def screen(k):
 meta,c,sg,r,_=load(k)
 ops=sg.operations();h=r.hkl;y=r.intensity
 d=c.d_spacing(h)
 rot=[np.array(o.rot)//o.DEN for o in ops]
 rt=np.unique(np.array(rot+[-r for r in rot]),axis=0)
 def canon(h):
  x=h@rt
  return x[(x@np.array([1000000,1000,1])).argmin(0),np.arange(len(h))]
 lookup={tuple(x):i for i,x in enumerate(h)}
 centric=bool(sg.is_centrosymmetric())
 e2=y.copy();strong=y/r.sigma>2
 for i in np.array_split(np.argsort(d),max(8,len(d)//140)):
  e2[i]/=max(1.e-6,y[i].mean())
 out={k:meta[k] for k in ['id','cell','formula','Z','sg','counts','n_work','n_selection']}
 out.update(dict(centric=centric,operations=len(ops),dmin_A=round(float(d.min()),3),fraction_gt2sig=round(float(strong.mean()),3),mean_abs_E2_minus_1=round(float(np.mean(abs(e2-1))),3)))
 laws=[]
 for law in meta['laws']:
  T=np.array(law['T'])
  p=np.array([lookup.get(tuple(x),-1) for x in canon(h@T.T)])
  i=np.where(p>np.arange(len(p)))[0];j=p[i]
  cc=float(np.corrcoef(e2[i].clip(0,10),e2[j].clip(0,10))[0,1])
  alpha=(1-np.sqrt((1-np.clip(cc,0,1))/(1+np.clip(cc,0,1))))/2
  laws.append(dict(id=law['id'],T=T.tolist(),rel_metric_error=round(law['metric_error'],7),pairs=len(i),normalized_pair_cc=round(cc,4),rough_minor_from_cc=round(float(alpha),3)))
 out['candidates']=laws
 return out
if __name__=='__main__':
 import sys
 for k in sys.argv[1:]:print(screen(k))
