import numpy as np
from bounds import chain,xor
def add(q,r):
    mass=np.array([1.])
    for p in q:mass=np.r_[mass*(1-p),mass*p]
    # one representative of each complement pair
    a,b=mass[:len(mass)//2],mass[::-1][:len(mass)//2]
    w=a+b
    u=np.minimum(a,b)/w
    gain=np.dot(w,np.maximum(u-r,0))
    assert abs(gain-(chain(q)-chain([*q,r])))<1e-13
    return gain
for d in [9,11,13,15,17]:
    q=.16*np.exp(-np.arange(2,d+3)/30)
    e=chain(q[:-1])
    g=add(q[:-1],q[-1])
    assert g>0
    print(d,e,g,1-xor([e-g]*(d+1))/xor([e]*(d+1)))
assert abs(add([.1]*9,.1))<1e-14
