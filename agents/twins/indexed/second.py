from branches import Controller,interface,read,W
from connectivity import components,read_structure
def defs(k):
 items=[u for u in interface(k)if u['name']in ['survey','inspect','relabel','reassess','finish']]
 props=dict(case=dict(type='string',enum=[k]),candidate=dict(type='string'))
 items.insert(2,dict(name='connectivity',description='Examine full symmetry-expanded molecular components, ring membership, corresponding sites, contacts and distances. Repeated topology is a hypothesis, not an identity constraint.',inputSchema=dict(type='object',properties=props,required=list(props),additionalProperties=False)))
 return items
class Session(Controller):
 def left(self):return {k:v for k,v in super().left().items() if k in ['relabel','reassess']}
 def do(self,name,x):
  if name=='connectivity':
   if x['case']!=self.k or self.lock.exists() or x['candidate']not in self.data['inspected']:raise ValueError('Inspect an existing model before comparing fragments.')
   self.data['calls']+=1
   return components(read_structure(self.io/(x['candidate']+'.json')))
  return super().do(name,x)
