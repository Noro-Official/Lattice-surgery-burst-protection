"""Achievability: window sign-parity decoder. In window k, h_k = prod_j sign(lambda_jk); windows give
independent BSC looks at s with bias beta_k. Error <= 1/2 prod_k sqrt(1-beta_k^2).  beta_k by Monte Carlo
(unbiased split estimator of beta_k^2).  Linear onset b_t=t/tau, faults p per edge per round."""
import sys, numpy as np
def run(m,p,tau,eps,w,S,rng,nmax):
    logbound=np.log(0.5); t0=0
    while t0<nmax:
        t1=min(t0+w,nmax); bt=np.minimum(np.arange(t0,t1)/tau,0.999); at=np.arctanh(np.maximum(bt,1e-12))
        sig=np.ones((S,m),dtype=np.int8); lam=np.zeros((S,m))
        for i,t in enumerate(range(t0,t1)):
            z=np.where(rng.random((S,m))<(1+bt[i])/2,1,-1)*sig
            lam+=at[i]*z
            f=rng.random((S,m-1))<p
            for e in range(m-1):
                sig[f[:,e],e]*=-1; sig[f[:,e],e+1]*=-1
        h=np.prod(np.sign(lam+1e-300*rng.standard_normal(lam.shape)),axis=1)
        b2=max(0.0,h[:S//2].mean()*h[S//2:].mean())
        logbound+=0.5*np.log(max(1e-300,1-min(b2,1-1e-15)))
        if logbound<=np.log(eps): return t1
        t0=t1
    return None
if __name__=="__main__":
    m=int(sys.argv[1]); p=float(sys.argv[2]); eps=float(sys.argv[3]); S=int(sys.argv[5])
    for tau in [float(x) for x in sys.argv[4].split(",")]:
        best=None
        for u in (0.6,1.2,2.2,4.0):
            w=max(2,int(round(u/(2*p))))
            n=run(m,p,tau,eps,w,S,np.random.default_rng(int(tau)+m),int(0.95*tau))
            if n is not None and (best is None or n<best[0]): best=(n,w)
        print(f"m={m} p={p} tau={tau:.0f} window-decoder n={best}",flush=True)
