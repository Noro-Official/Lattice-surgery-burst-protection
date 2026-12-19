from collections import defaultdict,deque
import math,json
from pathlib import Path
for d in [9,13,15]:
 n=int(open(f'{d}.map').readline().split()[0])
 edges={};adj=defaultdict(list)
 for line in open(f'{d}.edges'):
    i,j,b,p=line.split();i=int(i);j=int(j);b=int(b);p=float(p)
    k=min(i,j),max(i,j),b
    if i==j and not b:continue
    if k not in edges:adj[i].append((j,k));adj[j].append((i,k))
    edges[k]=p+(1-2*p)*edges.get(k,0.)
 start=(n,0);end=(n,1);Q=deque([start]);D={start:0};pred=defaultdict(list)
 while Q:
    u=Q.popleft()
    if end in D and D[u]>=D[end]:break
    for j,k in adj[u[0]]:
        v=j,u[1]^k[2]
        if v not in D:D[v]=D[u]+1;Q.append(v)
        if D[v]==D[u]+1:pred[v].append((u,k))
 def paths(u):
    if u==start:yield ();return
    for v,k in pred[u]:
        for r in paths(v):yield r+(k,)
 def risk(path):
    a=[1.]
    for k in path:
        p=edges[k];a=[x*(1-p) for x in a]+[x*p for x in a]
    return sum(min(x,y) for x,y in zip(a,a[::-1]))/2
 pp=set(tuple(sorted(x)) for x in paths(end))
 used=set();pack=[]
 for e,path in sorted(((risk(x),x) for x in pp),reverse=True):
    if not used.intersection(path):
        h=set();l=0
        for i,j,b in path:h.symmetric_difference_update([i]);h.symmetric_difference_update([j]);l^=b
        assert not h and l and len(set(path))==len(path)
        used.update(path)
        pack.append(dict(e=e,path=[(i,j,b,edges[i,j,b]) for i,j,b in path]))
 floor=-math.expm1(sum(math.log1p(-2*z['e']) for z in pack))/2
 print(d,D[end],len(pp),len(pack),floor,flush=True)
 Path(f'{d}_pack.json').write_text(json.dumps(dict(paths=pack,floor=floor)))
