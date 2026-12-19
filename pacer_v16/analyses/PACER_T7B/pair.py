exec(open('bridge.py').read().split('rep={')[0])
from itertools import groupby
# twenty interior target Z tracks, two symmetric outer columns plus the central ten
more=sorted([(x,y) for x,y,t in coords if t==19 and 20<x<38 and 0<y<18 and (x+y)%4==0 and (x,y) not in mask],key=lambda z:((z[0]-29)**2+(z[1]-9)**2,z))
tracks=mask+more[:10]
rep={ids[x,y,t]:ids[x,y,t+1] for x,y in tracks for t in range(19,69,2)}
assert len(rep)==500
rows=[l for l in s.splitlines() if l.startswith('DETECTOR')]
meas=0; offsets=[]
for l in s.splitlines():
    if l.startswith('DETECTOR'):offsets.append(meas)
    if l.split(' ')[0] in ('MR','M','MX'):meas+=len(l.split())-1
for i,j in rep.items():
    active=set()
    for h in [i,j]:active.symmetric_difference_update([int(a)+offsets[h] for a in re.findall(r'rec\[(-?\d+)\]',rows[h])])
    assert len(active)==2
    rows[j]=rows[j].split(' rec')[0]+''.join(f' rec[{a-offsets[j]}]' for a in sorted(active))
it=iter(rows);s='\n'.join(next(it) if l.startswith('DETECTOR') else l for l in s.splitlines())
text=open('quiet.py').read().split('import numpy')[1]
text='import numpy'+text.replace("('cut',str(orig))","('full',str(orig))").replace("it=iter(keep)","it=iter(keep if label=='bridge' else np.ones(len(keep),bool))").replace('==20320',' in (20320,20820)').replace('d[:,keep]','d[:,keep] if i else d').replace("'quiet.npy'","'pair.npy'")
exec(text)
print('distance',len(c.shortest_graphlike_error()),flush=True)
