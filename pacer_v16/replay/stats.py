import numpy as np
from scipy.stats import beta
a=np.load('confirmrisk79.npy')
assert len(a)==8192
u=np.minimum(a,.01).mean()
lo=u-.01*np.sqrt(np.log(40)/16384)
k=int(open('cb.log').read().split()[-1])
hi=beta.ppf(.975,k+1,16384-k)
print(a.mean(),u,lo,k,hi,lo/hi)
