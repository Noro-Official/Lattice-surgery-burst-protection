"""Brute-force check of the 2-track segment Bhattacharyya identity and bounds used in the genie converse."""
import numpy as np, itertools
from scipy.stats import binom
def exact_BC(a,b,l):
    # sufficient stat per track: number k of reports agreeing with orientation 0 -> lambda = 2a(2k-l)
    k=np.arange(l+1); lam=2*a*(2*k-l)
    # P(y|c) for track as distribution over k (multiplicity included): P(k|0)=Bin(l,(1+b)/2), P(k|1)=Bin(l,(1-b)/2)
    P0=binom.pmf(k,l,(1+b)/2); P1=binom.pmf(k,l,(1-b)/2)
    BC=0.0
    for i in range(l+1):
        for j in range(l+1):
            ps0=0.5*(P0[i]*P0[j]+P1[i]*P1[j]); ps1=0.5*(P0[i]*P1[j]+P1[i]*P0[j])
            BC+=np.sqrt(ps0*ps1)
    M=0.5*(P0+P1); t=np.tanh(lam/2)
    beta=np.sum(M*t**2); gamma=np.sum(M*t**4)
    barb=l*a**2*(1-b**2)+(l*a*b)**2
    I=l*np.log(np.cosh(a))
    return BC,beta,gamma,barb,I
print(" b     l   G=-lnBC   -ln(1-beta^2/2-gamma^2/2)  -ln(1-barb^2/2-...)   I+ln2/2   v^2/2")
for b in (0.02,0.05,0.1,0.3):
    a=np.arctanh(b)
    for l in (5,50,200,1000):
        BC,beta,gamma,barb,I=exact_BC(a,b,l)
        G=-np.log(BC); ub1=-np.log(1-beta**2/2-gamma**2/2)
        gb=min(1.0,barb); ub2=-np.log(max(1e-300,1-gb**2/2-min(gb,(3*barb**2))**2/2)) if gb<1 else np.inf
        v=l*a**2
        flag="" if G<=ub1+1e-12 and G<=I+np.log(2)/2+1e-12 else "  <-- VIOLATION"
        print(f"{b:5} {l:5}  {G:.3e}   {ub1:.3e}   {ub2:.3e}   {I+np.log(2)/2:.3e}   {v*v/2:.3e}{flag}")
x=np.linspace(0,1,100001); print("min of sqrt(1-x)-(1-x/2-x^2/2) on [0,1]:", (np.sqrt(1-x)-(1-x/2-x**2/2)).min())
