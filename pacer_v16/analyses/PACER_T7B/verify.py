import json,numpy as np,hashlib,math
from scipy.stats import binomtest
from pathlib import Path
assert hashlib.sha256(Path('freeze.json').read_bytes()).hexdigest()=='d2e68d4ccbaac86c69d86243c0a5788d7ec186c2df000849a97fa71693691355'
for label in ['T6','T7']:
    used=set();risks=[]
    for z in json.load(open(label+'.json'))['paths']:
        h=set();l=0;a=[1.]
        for x,y,b,p in z['path']:
            k=str((x,y,b));assert k not in used;used.add(k)
            for v in (x,y):
                if v!='*': h.symmetric_difference_update([str(v)])
            l^=b
            a=[v*p for v in a]+[v*(1-p) for v in a]
        assert l==1 and not h
        risks.append(sum(min(i,j) for i,j in zip(a,a[::-1]))/2)
    print(label,len(risks),-math.expm1(sum(math.log1p(-2*p) for p in risks))/2)
cut,bridge=np.load('quiet.npy')[:,:,1];full,pair=np.load('pair.npy')[:,:,1]
for name,v in [('cut',cut),('bridge',bridge),('full',full),('pair',pair)]:
    print(name,v.sum(),len(v),binomtest(v.sum(),len(v)).proportion_ci())
print('control vs bridge',binomtest(int(sum(cut&~bridge)),int(sum(cut^bridge))).pvalue)
