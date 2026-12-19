from pathlib import Path
import re,ast,json
masks=ast.literal_eval(Path("t7.py").read_text().split('MATCHED_TARGET_Z_COORDS = ')[1].split('}')[0]+'}')
for d in [9,13,15]:
 s=Path(f'{d}.stim').read_text()
 coords=[tuple(map(int,t.split(', '))) for t in re.findall(r'DETECTOR\(([^)]+)\)',s)]
 ids={c:i for i,c in enumerate(coords)}
 a=2*d+1; z=a+50; mask=masks[d]
 seam=[(x,y) for x,y,t in coords if t==a and y in (2*d,2*d+2) and x<=2*d and (x+y)%4==0]
 more=sorted([(x,y) for x,y,t in coords if t==a and 2*d+2<x<4*d+2 and 0<y<2*d and (x+y)%4==0 and (x,y) not in mask],key=lambda v:((v[0]-3*d-2)**2+(v[1]-d)**2,v))
 maps=[{},*[{ids[x,y,t]:-1 for x,y in track for t in range(a,z)} for track in (seam,mask)],{ids[x,y,t]:ids[x,y,z] for x,y in mask for t in range(a,z)},{ids[x,y,t]:ids[x,y,t+1] for x,y in mask+more[:d+1] for t in range(a,z,2)}]
 with open(f'{d}.map','w') as out:
    print(len(coords),len(maps),file=out)
    for i,r in enumerate(maps):
        assert len(r)==(50*(d+1) if i else 0)
        print(*(r.get(j,j) for j in range(len(coords))),file=out)
