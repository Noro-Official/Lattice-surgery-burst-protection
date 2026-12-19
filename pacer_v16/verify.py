"""Independent small-system enumeration and reproducibility checks. Run inside V16."""
import numpy as np, math
from itertools import product
from scipy.stats import beta,binomtest
from scipy.optimize import brentq
from pathlib import Path
def exact(m,n,p,b):
 s=np.arange(2**m)
 bits=(s[:,None]>>np.arange(m))&1
 parity=(-1.)**bits.sum(1)
 dist=(bits[None,:,:]!=bits[:,None,:]).sum(2)
 law=np.ones((1,len(s)))/len(s)
 for t in range(n):
  if t:
   for j in range(m-1): law=(1-p)*law+p*law[:,s^(3<<j)]
  q=(1-b[t])/2
  emit=q**dist*(1-q)**(m-dist)
  law=(law[:,None,:]*emit[None,:,:]).reshape(-1,len(s))
 marginal=law.sum(1);signal=(law*parity).sum(1)
 assert abs(marginal.sum()-1)<1e-10
 risk=(1-abs(signal).sum())/2
 square=(signal**2/marginal).sum()
 # Independent connectivity enumeration by all subsets
 node=lambda t,j:0 if j==0 else 1 if j==m else 2+t*(m-1)+j-1
 edges=[(node(t,j),node(t,j+1),b[t]**2) for t in range(n) for j in range(m)]
 edges+=[(node(t,j),node(t+1,j),1-2*p) for t in range(n-1) for j in range(1,m)]
 connected=0
 for z in range(1<<len(edges)):
  colors=list(range(2+n*(m-1)));prob=1.
  for k,(u,v,q) in enumerate(edges):
   if (z>>k)&1:
    prob*=q
    if colors[u]!=colors[v]:colors=[colors[u] if x==colors[v] else x for x in colors]
   else:prob*=1-q
  if colors[0]==colors[1]:connected+=prob
 B=max(b)**2;D=(1-p)/p
 assert square<=connected+1e-10 and risk>=(1-connected)/4-1e-10
 lower=.25*np.exp(-n*B*(2*B*D)**(m-1)/((1-B**m)*(1-2*B*D))) if 2*B*D<1 else 0
 assert risk>=lower-1e-10
 return risk,square,connected,lower
for m,n in [(2,3),(3,2),(4,2),(5,2)]:
 for p in [.08,.25,.5]:
  for b in [.12,.45]:
   print('exact',m,n,p,b,*exact(m,n,p,np.linspace(b/2,b,n)))
for d in (9,11,13,15,17):
 a=np.load('counts%d.npy'%d);assert (a.sum(-1)==10000).all()
 totals=a[:,:,:,1:].sum((0,2,3))
 h=a[:,1,0,2:].sum(1);c=a[:,2,0,2:].sum(1)
 r=a[:,1:3,:,1:].sum((2,3));g=np.random.default_rng(924+d)
 samples=g.multinomial(256,np.ones(256)/256,20000)@r
 ok=samples[:,1]>0
 print('M1',d,totals,h.sum(),c.sum(),np.quantile(samples[ok,0]/samples[ok,1],[.005,.995]),'undefined',sum(~ok))
for i,cap in [(108,.05),(42,.001)]:
 risk=np.load('replay/v16risk%d.npy'%i)
 upper=beta.ppf(.9875,1+(i==42),8192-(i==42))
 lower=np.minimum(cap,risk).mean()-cap*np.sqrt(np.log(80)/16384)
 print('target',i,lower,upper,lower/upper)
a=np.loadtxt('replay/paired_fixed.log')[:,1:]
old=np.loadtxt('replay/paired.log')[:,1:]
assert np.array_equal(a.reshape(-1,2,2,2).sum(2),old.reshape(-1,2,2,2).sum(2))
print('paired',a.sum(0),'excluding 108',np.delete(a,27,axis=0).sum(0))
x=a[:,[2,3]].sum(1)-a[:,[4,5]].sum(1)
print('paired CI ppm',np.quantile(np.random.default_rng(961).choice(x,(20000,32)).mean(1)/256*1e6,[.025,.975]))
print('sign',binomtest(sum(x>0),sum(x!=0)).pvalue)
bank=np.load('replay/bankrisk108.npy')
lower=(np.minimum(.05,bank).mean()-.05*np.sqrt(np.log(40)/16384))/128
print('bank lower',lower)
if all(Path('replay/bank%d.log'%j).exists() for j in range(3)):
 a=np.vstack([np.loadtxt('replay/bank%d.log'%j,usecols=(2,3)) for j in range(3)])
 if len(a)==128:
  assert sorted(a[:,0])==list(range(128))
  k=a[:,1].sum()
  upper=brentq(lambda x:x-k+(k*np.log(k/x) if k else 0)-np.log(40),max(k,1e-10),131072)/131072
  print('bank held',k,k/131072,upper,lower/upper)
a=np.loadtxt('replay/population.log')
if len(a)==384:
 assert np.array_equal(a[:,0],np.arange(384))
 for x in [a[:128,1],a[128:,1]]:print('screen',x.mean(),x.argmax(),x.max(),x.max()/x.sum())
