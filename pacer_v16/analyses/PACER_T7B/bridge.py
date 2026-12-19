exec(open('audit.py').read().split('for k,v in cuts.items()')[0])
# quotient syndromes by XORing all 51 consecutive temporal differences at each selected target coordinate
ids={v:i for i,v in enumerate(coords)}
rep={i:ids[(*coords[i][:2],69)] for i in cuts['T7']}
def combine(ds):
    a=set()
    for i in ds:a.symmetric_difference_update([rep.get(i,i)])
    return tuple(sorted(a))
errors=[(combine(ds),b,p) for ds,b,p in errors]
import re
lines=s.splitlines();rows=[l for l in lines if l.startswith('DETECTOR')]
meas=0; offsets=[]
for l in lines:
    if l.startswith('DETECTOR'):offsets.append(meas)
    if l.split(' ')[0] in ('MR','M','MX'):meas+=len(l.split())-1
assert meas==stim.Circuit(s).num_measurements
for xy in mask:
    js=[ids[(*xy,t)] for t in range(19,70)]
    active=set()
    for i in js:
        rr=[int(a)+offsets[i] for a in re.findall(r'rec\[(-?\d+)\]',rows[i])]
        assert len(rr)==2
        active.symmetric_difference_update(rr)
    assert len(active)==2
    j=js[-1];rows[j]=rows[j].split(' rec')[0]+''.join(f' rec[{a-offsets[j]}]' for a in sorted(active))
it=iter(rows);s='\n'.join(next(it) if l.startswith('DETECTOR') else l for l in lines)
test('bridge',cuts['T7'])
