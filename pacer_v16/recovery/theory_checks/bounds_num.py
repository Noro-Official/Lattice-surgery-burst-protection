"""Numerical evaluation of (i) the refresh-genie converse (any m>=2) and (ii) the window sign-parity
achievability bound (given m), for linear onset b_t = t/tau, fault prob p per edge per round."""
import sys, numpy as np
from numpy.polynomial.hermite_e import hermegauss
gx,gw=hermegauss(40); gw=gw/gw.sum()
def Gseg(I2,v):
    # G = 2*I_seg - ln E sqrt((cosh l1 + cosh l2)/2), l_j ~ N(0,4v) (tilted law, Gaussian approx)
    s=2*np.sqrt(v); L1=s*gx[:,None]; L2=s*gx[None,:]
    W=gw[:,None]*gw[None,:]
    # stable: log of sqrt((cosh a+cosh b)/2)
    m=np.maximum(np.abs(L1),np.abs(L2))
    val=0.5*(m+np.log((np.exp(np.abs(L1)-m)+np.exp(-np.abs(L1)-m)+np.exp(np.abs(L2)-m)+np.exp(-np.abs(L2)-m))/4))
    mx=val.max(); lE=mx+np.log(np.sum(W*np.exp(val-mx)))
    return I2-lE
def genie_n(tau,p,eps,nmax,draws=30,rng=np.random.default_rng(1)):
    t=np.arange(nmax); a=np.arctanh(np.minimum(t/tau,0.999)); lc=np.log(np.cosh(a)); a2=a*a
    Gs=np.zeros(nmax)
    for _ in range(draws):
        marks=np.where(rng.random(nmax)<2*p)[0]; edges=np.concatenate([[0],marks[marks>0],[nmax]])
        cl=np.concatenate([[0],np.cumsum(lc)]); ca=np.concatenate([[0],np.cumsum(a2)])
        # G of each segment truncated at n: accumulate exponent at each n (completed segments + current partial)
        acc=0.0
        for k in range(len(edges)-1):
            s0,s1=edges[k],edges[k+1]
            # partial segment values at each n in (s0,s1]
            ns=np.arange(s0+1,s1+1)
            # evaluate G on a coarse grid of the partial lengths for speed
            idx=np.unique(np.linspace(0,len(ns)-1,min(len(ns),12)).astype(int))
            gv=np.array([Gseg(2*(cl[n]-cl[s0]),ca[n]-ca[s0]) for n in ns[idx]])
            Gs[ns-1]+=acc+np.interp(np.arange(len(ns)),idx,gv)
            acc+=gv[-1]
    G=Gs/draws
    lb=np.log(0.5)-G-np.sqrt(2*G)        # P_e >= 1/2 exp(-G - sqrt(2G))  (V <~ 8G, small-signal)
    ok=np.where(lb<=np.log(eps))[0]
    return (ok[0]+1) if len(ok) else None
if __name__=="__main__":
    p=float(sys.argv[1]); eps=float(sys.argv[2])
    for tau in [float(x) for x in sys.argv[3].split(",")]:
        nmax=int(min(0.95*tau,20*(np.log(1/eps)*p*tau**4)**0.2+50))
        n=genie_n(tau,p,eps,nmax)
        print(f"tau={tau:.0f} p={p} eps={eps} genie_converse_n={n}  fault-free n0~{(6*tau**2*np.log(1/(2*eps)))**(1/3):.0f}  (10 L p tau^4)^(1/5)={(10*np.log(1/(2*eps))*p*tau**4)**0.2:.0f}",flush=True)
