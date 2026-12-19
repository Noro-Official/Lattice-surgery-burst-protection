"""Exact-ML hold vs tau for linear onset with seam faults, small m. Tests the scrambled law n ~ tau^{2m/(2m+1)}."""
import sys, numpy as np, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, "../model")
from fflayer import simulate_layer as simulate_ff
m=int(sys.argv[1]); p=float(sys.argv[2]); eps=float(sys.argv[3]); shots=int(sys.argv[4])
for tau in [float(x) for x in sys.argv[5].split(",")]:
    L=np.log(1/(2*eps)); n0=(6*tau**2*L)**(1/3)
    nmax=int(min(0.95*tau, 3*max(n0, 2.3*np.sqrt(p)*tau, 2*(5*L*p*tau**4)**0.2))+50)
    b=np.minimum(np.arange(nmax)/tau,0.999)
    cps=sorted(set(np.unique(np.geomspace(20,nmax,60).astype(int))))
    res={}
    for pp in (0.0,p):
        o=simulate_ff(m,b,pp,shots,cps,np.random.default_rng(int(tau)+m))
        r=np.array([o[c][0] for c in cps]); ok=np.where(r<=eps)[0]
        if len(ok)==0: res[pp]=None; continue
        i=ok[0]
        if i==0: res[pp]=cps[0]; continue
        # log-linear interpolation of the crossing
        x0,x1=np.log(cps[i-1]),np.log(cps[i]); y0,y1=np.log(r[i-1]),np.log(r[i])
        res[pp]=float(np.exp(x0+(np.log(eps)-y0)*(x1-x0)/(y1-y0)))
    print(f"m={m} p={p} tau={tau:.0f} n_faultfree={res[0.0]} n_faults={res[p]} Lambda={p**1.5*tau:.2f}",flush=True)
