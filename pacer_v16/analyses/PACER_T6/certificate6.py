from bounds import chain,xor
import numpy as np,math
from pathlib import Path
from scipy.stats import beta,binomtest
# grant every other fault and the ideal report record, retain only injected independent flips
for d in [9,11,13,15,17]:
    q=.16*np.exp(-(np.arange(d)+2)/30)
    risk=xor([chain(q)]*(d+1))
    # unconditional upper bound for optimal repetition risk in isolated report model
    p=.16*np.exp(-(np.arange(d+50)+2)/30)
    upper=.5*(d+1)*np.prod(2*np.sqrt(p*(1-p)))
    print(d,risk,upper)
    if d==9: lb=risk
if Path('pilotB.npy').exists():
    x=np.load('pilotB.npy')
    n=x.shape[2]; k=int(x[1,0,:,1].sum())
    print(n,k,beta.ppf(.99,k+1,n-k),lb)
    for a in [0,1]:
        for j in [1,2]:
            b=x[a,0,:,1];c=x[a,j,:,1]
            u=int((~b&c).sum());v=int((b&~c).sum())
            print(a,j,u,v,binomtest(u,u+v).pvalue if u+v else 1)
