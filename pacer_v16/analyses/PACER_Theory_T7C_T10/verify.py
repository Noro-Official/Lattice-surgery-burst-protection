from pathlib import Path
import json,math,hashlib,re,ast
assert hashlib.sha256(Path('freeze.json').read_bytes()).hexdigest()=='d2e68d4ccbaac86c69d86243c0a5788d7ec186c2df000849a97fa71693691355'
assert hashlib.sha256(Path('t7.py').read_bytes()).hexdigest()=='998bcb77282a92a3c6cc686d70c53ef5b43790a01b67e6262417d7289439f78c'
for d in [9,13,15]:
    coords=[tuple(map(int,t.split(', '))) for t in re.findall(r'DETECTOR\(([^)]+)\)',Path(f'{d}.stim').read_text())]
    n=len(coords)
    for l in Path(f'{d}.paths').read_text().splitlines():
        _,j,k,*p=map(int,l.split())
        assert k==len(p)-1 and p[0]^p[-1]==1
        if j==2:
            print(d,k,[coords[i//2] if i//2<n else 'boundary' for i in p])
    pack=json.load(open(f'{d}_pack.json'))
    used=set();es=[]
    for rec in pack['paths']:
        ends=set();b=0; mass=[1.]
        for i,j,label,q in rec['path']:
            edge=(i,j,label);assert edge not in used;used.add(edge);b^=label
            ends.symmetric_difference_update([i]);ends.symmetric_difference_update([j])
            mass=[x*q for x in mass]+[x*(1-q) for x in mass]
        assert b==1 and not ends
        es.append(sum(map(min,mass,mass[::-1]))*.5)
    assert abs(-math.expm1(sum(math.log1p(-2*p) for p in es))/2-pack['floor'])<1e-14
