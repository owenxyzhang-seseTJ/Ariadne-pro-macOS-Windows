"""Unwrap a periodic atom graph, enumerate finite components and compare recurring ligand positions."""
from motifs import *
from collections import Counter,defaultdict
def components(m):
 # Expand all symmetry copies before building a periodic bond graph. Label C/N/O/F identically in motif comparisons.
 rows=[(i+1,a.element,p%1) for i,a in enumerate(m.atoms)for p,_ in unique_sites(m,a)]
 pos=np.array([q[2]for q in rows]);mat=m.cell.matrix
 images=np.array(list(product([-1,0,1],repeat=3)))
 tree=cKDTree(((pos[None]+images[:,None]).reshape(-1,3))@mat.T)
 G=nx.Graph();metal=[];M=defaultdict(list)
 for i,(idx,el,_) in enumerate(rows):
  if g.Element(el).is_metal:metal.append(i)
  else:G.add_node(i,t='X' if el in light else el)
 def tag(i):return rows[i][1]+str(rows[i][0])
 for i,(k,e,x)in enumerate(rows):
  for j in tree.query_ball_point(mat@x,3.3):
   b=j%len(rows);y=images[j//len(rows)]
   if b==i and not np.any(y):continue
   dest=rows[b][1];d=float(np.linalg.norm(mat@(pos[b]+y-x)))
   if not link(e,dest,d):continue
   if i in metal:M[i].append((b,d))
   elif b not in metal and b>=i:G.add_edge(i,b,d=d,shift=y.tolist(),first=i)
 shells=[];seen=set()
 for i in metal:
  if rows[i][0] in seen:continue
  seen.add(rows[i][0]);shells.append([tag(i),[tag(j)+'@%.3f'%d for j,d in sorted(M[i],key=lambda q:q[1])]])
 records=[];classes=[];seen=set();equivalent=[];matched=[]
 for group in sorted(nx.connected_components(G),key=lambda c:(-len(c),min(c))):
  sk=tuple(sorted(rows[i][0]for i in group))
  if sk in seen:continue
  seen.add(sk);H=G.subgraph(group)
  origin=min(group);offset={origin:np.zeros(3,int)};periodic=False
  for i,j in nx.bfs_edges(H,origin):
   q=H[i][j];v=np.array(q['shift'])*(1 if q['first']==i else -1);offset[j]=offset[i]+v
  for i,j,q in H.edges(data=True):
   if np.any(offset[j]-offset[i]!=np.array(q['shift'])*(1 if q['first']==i else -1)):periodic=True
  cycles=nx.cycle_basis(H)
  label='L'+str(len(records)+1)
  links=sorted(set(tag(j)+'→'+tag(i)for i,v in M.items()for j,d in v if j in H))
  lengths=['%s-%s %.3f'%(tag(i),tag(j),attr['d'])for i,j,attr in H.edges(data=True)]
  out=dict(group=label,composition=dict(Counter(rows[j][1]for j in group)),periodic=bool(periodic),contacts=links,cycles=[[tag(j)for j in r] for r in cycles],bonds=lengths)
  records.append(out)
  if periodic or len(group)<2:continue
  for ref,ident in classes:
   if len(ref)!=len(H):continue
   maps=nx.isomorphism.GraphMatcher(ref,H,node_match=lambda a,b:a['t']==b['t']).isomorphisms_iter()
   def cost(mapping):
    # Index by edge length and coordination, with no use of the light-element label.
    val=sum((q['d']-H[mapping[i]][mapping[j]]['d'])**2 for i,j,q in ref.edges(data=True))
    return val
   import itertools
   options=list(itertools.islice(maps,100))
   if not options:continue
   candidate=min(options,key=cost)
   clashes=[[tag(i),tag(j)]for i,j in candidate.items()if rows[i][1]!=rows[j][1]]
   if not periodic and (cost(candidate)/max(1,ref.number_of_edges()))**.5 <= .08:
    matched += [(rows[i][0]-1,rows[j][0]-1)for i,j in candidate.items() if rows[i][1] in light and rows[j][1] in light and rows[i][0]!=rows[j][0]]
   equivalent.append(dict(components=[ident,label],topology_only=True,edge_rms_A=round(float((cost(candidate)/max(1,ref.number_of_edges()))**.5),4),different_labels=clashes))
   break
  else:classes.append((H,label))
 L=typed(m);M=mults(m)
 def conflicts(a):return sum(a[i]!=a[j] for i,j in matched)
 before=conflicts(L);proposals=[]
 # Only sites in an inconsistent pair can improve the score in a transposition.
 idx={a for i,j in matched if L[i]!=L[j]for a in (i,j)}
 for i,j in sorted({tuple(sorted((i,j)))for i in idx for j in range(len(L)) if L[i]!=L[j] and L[j] in light and M[i]==M[j]}):
  alt=L.copy();alt[i],alt[j]=L[j],L[i];after=conflicts(alt)
  if after<before:proposals.append(dict(changes=['S%d=%s'%(a+1,alt[a])for a in (i,j)],remaining=after))
 proposals.sort(key=lambda q:(q['remaining'],q['changes']))
 return dict(metal_shells=shells,fragments=records,comparisons=equivalent,disagreements=before,compatible_exchanges=proposals[:18],possible=len(proposals),criterion='Independent finite motifs aligned by topology with bond RMS difference <=0.08 A. Similarity is a hypothesis to test.')
