exec(open('audit.py').read().split('def test(')[0])
import math,itertools,json
def calc(name,drop):
    def show(k):return coords[k] if k>=0 else '*'
    edges={};adj=defaultdict(list)
    for ds,b,p in errors:
        i,j=sorted(([x for x in ds if x not in drop]+[-1,-1])[:2])
        if i==j and not b:continue
        k=(i,j,b)
        if k not in edges:adj[i].append((j,k));adj[j].append((i,k))
        edges[k]=p+(1-2*p)*edges.get(k,0.)
    # All shortest boundary paths carry exactly one L1 edge, since L1 occurs at the top boundary of this component or along the frame.
    start=(-1,0);end=(-1,1);Q=deque([start]);D={start:0};pred=defaultdict(list)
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
            used.update(path)
            pack.append(dict(e=e,path=[(show(i),show(j),b,edges[i,j,b]) for i,j,b in path]))
    floor=-math.expm1(sum(math.log1p(-2*z['e']) for z in pack))/2
    print(name,D[end],len(pp),len(pack),floor,pack[0],flush=True)
    Path(name+'.json').write_text(json.dumps(dict(paths=pack,floor=floor)))
calc('T7',cuts['T7'])
calc('T6',cuts['T6'])
