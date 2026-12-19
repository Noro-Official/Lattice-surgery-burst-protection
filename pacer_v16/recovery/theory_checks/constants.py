import numpy as np
from scipy.optimize import minimize_scalar
def T(m,u,N=800):
    x=(np.arange(N)+0.5)/N; K=np.exp(-u*np.abs(x[:,None]-x[None,:]))/N
    v=np.ones(N)/1.0
    for _ in range(m-1): v=K@v
    return v.mean()
print("kappa_m: achievability rate kappa_m b^{2m}/p^{m-1} (window sign-parity decoder, small signal)")
for m in (2,3,4,6,10,16,25):
    f=lambda lu: -((np.exp(lu))**(m-1)*T(m,np.exp(lu))**2)
    r=minimize_scalar(f,bounds=(np.log(0.05),np.log(200)),method='bounded')
    u=np.exp(r.x); val=-r.fun
    kap=0.5*(2/np.pi)**m*2**(-(m-1))*val
    # implied hold prefactor: n = ((2m+1) L p^{m-1} tau^{2m}/(kappa c^{2m}))^{1/(2m+1)}
    print(f" m={m:2d} u*={u:6.3f} T(u*)={T(m,u):.3f} kappa_m={kap:.3e}  kappa^(-1/(2m+1))={kap**(-1/(2*m+1)):.3f}")
