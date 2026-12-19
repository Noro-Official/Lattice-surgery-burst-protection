from bounds import chain,xor
import numpy as np
for d in [9,11,13,15,17]:
    q=.16*np.exp(-np.arange(2,d+52)/30)
    err=xor([chain(q[:d])]*(d+1))
    for h in range(51):
        a=q[:d+h]; u=.5*(d+1)*np.prod(2*np.sqrt(a*(1-a)))
        if u<err:
            print(d,h,err,u)
            break
