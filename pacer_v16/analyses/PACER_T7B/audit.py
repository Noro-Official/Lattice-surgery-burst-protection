from collections import defaultdict,deque
import ast,re,stim,hashlib
from pathlib import Path
assert hashlib.sha256(Path('t7.py').read_bytes()).hexdigest()=='998bcb77282a92a3c6cc686d70c53ef5b43790a01b67e6262417d7289439f78c'
mask=ast.literal_eval(Path('t7.py').read_text().split('MATCHED_TARGET_Z_COORDS = ')[1].split('}')[0]+'}')[9]
s=Path('B.stim').read_text()
coords=[tuple(map(int,t.split(', '))) for t in re.findall(r'DETECTOR\(([^)]+)\)',s)]
late={i for i,(x,y,t) in enumerate(coords) if 19<=t<69}
t6=set()
for t in range(19,69):
 t6.update([i for i,(x,y,z) in enumerate(coords) if z==t and 20<x<38 and (x+y)%4==0 and 0<y<18][:10])
print('T6',sorted(set(coords[i][:2] for i in t6)))
cuts={'full':set(),'seam':{i for i in late if coords[i][1] in (18,20) and coords[i][0]<=18 and sum(coords[i][:2])%4==0},'T7':{i for i in late if coords[i][:2] in mask},'T6':t6}
errors=[]
for l in open('b.dem'):
 if not l.startswith('error'):continue
 p,*a=l.split();ds=tuple(int(x[1:]) for x in a if x[0]=='D')
 if len(ds)<=2:errors.append((ds,int('L1' in a),float(p[6:-1])))
def test(name,drop):
 assert len(drop) in (0,500),len(drop)
 G=defaultdict(dict)
 for ds,b,p in errors:
    x,y=([i for i in ds if i not in drop]+[-1,-1])[:2]
    if x==y and not b:continue
    for i,j in [(x,y),(y,x)]:
        G[i][j,b]=max(G[i].get((j,b),0),p)
 source=(-1,0);target=(-1,1)
 Q=deque([source]);D={source:0};N={source:1};prev={}
 while Q:
    u=Q.popleft()
    for (j,b),p in G[u[0]].items():
        v=j,u[1]^b
        if v not in D:
            D[v]=D[u]+1;Q.append(v);prev[v]=u;N[v]=0
        if D[v]==D[u]+1:N[v]+=N[u]
 path=[];v=target
 while v!=source:
    u=prev[v];path.append((coords[u[0]] if u[0]>=0 else '*',v[1]^u[1]));v=u
 it=iter(i not in drop for i in range(len(coords)))
 c=stim.Circuit('\n'.join(l for l in s.splitlines() if not l.startswith('DETECTOR') or next(it)))
 print(name,'boundary',D[target],N[target]//2,path,'stim',len(c.shortest_graphlike_error()),flush=True)
for k,v in cuts.items():test(k,v)
