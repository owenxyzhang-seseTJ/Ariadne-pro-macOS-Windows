"""Adapter for independent projection seeds. Each branch has a private workspace."""
from pathlib import Path
import json,numpy as np,gemmi as g,os
from ariadne_xtal import Cell, Reflections
W=Path(__file__).resolve().parents[1]
def load(k):
 d=W/'run'/k/os.environ['ACTIVE_LAW']
 a=json.loads((W/'study'/k/'input.json').read_text())
 a['laws']=[dict(id='single',T=np.eye(3,dtype=int).tolist(),metric_error=0.)]
 out=[]
 for label in ('work','selection'):
  b=np.load(d/(label+'.npz'));out.append(Reflections(b['h'],b['y'],b['sig']))
 return a,Cell(*a['cell']),g.SpaceGroup(a['sg']),*out
def screen(k):
 from mixture import load_mixture
 a,work,sel=load_mixture(k)
 return work.diagnostics(work.initial())
