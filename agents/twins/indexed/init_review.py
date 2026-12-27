"""Use the submitted coordinates and the experimental data only. No prior decisions or evaluation data are supplied."""
from branches import Controller,read,read_structure,W
import sys
k=sys.argv[1];c=Controller(k)
q=read(W/'seed.json')
v=c.record('M01',read_structure(W/'seed_structure.json'),q['fractions'],'initial')
c.save()
