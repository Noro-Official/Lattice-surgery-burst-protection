import csv,numpy as np,sys
from pathlib import Path
root=Path(sys.argv[1])
f=root/'output/PACER_MCEWEN_MAIN_SPATIAL_20261122/burst_windows.csv'
lookup={Path(r['member']).stem:r['packed_file'] for r in csv.DictReader((root/'tmp/mcewen_main_complete/members.tsv').open(),delimiter='\t')}
rows=[]
for r in csv.DictReader(f.open()):
 i=int(r['index']); x=np.memmap(root/'tmp/mcewen_main_complete'/lookup[r['acquisition']],mode='r',dtype='<u4')
 t=int(r['anchors_us'].split()[0])//100
 if t<100 or t+500>len(x):continue
 rows.append([i,t]+[np.mean((~x[t+j:t+j+20])&1) for j in [-100,0,100,480]])
np.savetxt('events.csv',rows,delimiter=',')
a=np.array(rows);v=np.array([a[a[:,0]==i,2:].mean(0) for i in np.unique(a[:,0])])
print(a.shape,v.shape,v.mean(0))
b=v[:,1]-v[:,3];print(np.quantile(np.random.default_rng(777).choice(b,(20000,len(b))).mean(1),[.025,.975]),sum(b>0))
