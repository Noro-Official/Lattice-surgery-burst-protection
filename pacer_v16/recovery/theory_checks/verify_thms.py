import numpy as np
from scipy.stats import binom, norm
from scipy.special import expit
rng=np.random.default_rng(7)
print("== Eq.(window): e*2sqrt(pi I)e^I -> 1 for many small a")
for b in (0.2,0.1,0.05):
    a=np.arctanh(b)
    for I_target in (5,10,20):
        n=int(round(I_target/np.log(np.cosh(a)))); k=np.arange(n+1)
        S=a*(2*k-n); P=binom.pmf(k,n,(1+b)/2); e=np.sum(P*expit(-2*np.abs(S)))
        I=n*np.log(np.cosh(a)); print(f" b={b} I={I:5.1f} ratio={e*2*np.sqrt(np.pi*I)*np.exp(I):.3f}")
print("== Thm 7 Step 2: -log r_N / log m -> 4(lam - sqrt lam)  (Gaussian tracks S~N(2I,2I))")
for lam in (1.5,2.25,3.0):
    row=[]
    for m in (10**3,10**5,10**7):
        L=np.log(m); I=lam*L; vals=[]
        for _ in range(20):
            # sample min-dominated sum exactly: r = 1/2(1-prod tanh|S|); use log-sum of e^{-2|S|}
            S=rng.normal(2*I,np.sqrt(2*I),size=min(m,10**7))
            r=0.5*(1-np.exp(np.sum(np.log(np.tanh(np.abs(S))))))
            vals.append(-np.log(max(r,1e-300))/L)
        row.append(f"m=1e{int(np.log10(m))}: {np.median(vals):.3f}")
    print(f" lam={lam}: target {4*(lam-np.sqrt(lam)):.3f} | "+"  ".join(row))
print("== Prop 5: pair-damage sum vs closed form (linear onset, Gaussian evidence)")
for (c,tau,n) in ((1.0,1e4,300),(1.0,1e5,1500),(0.5,1e5,2000)):
    beta=1; l=3; t=np.arange(n); b=np.minimum(c*t/tau,0.999); a=np.arctanh(b)
    Ic=np.concatenate([[0],np.cumsum(np.log(np.cosh(a)))]); I=Ic[-1]
    tot=0
    for t0 in range(1,n):
        Ipre=Ic[t0]; Ipost=I-Ipre
        P=norm.cdf((2*Ipre-2*Ipost)/np.sqrt(2*Ipre+2*Ipost)); tot+=2*P*(1-P)
    pred=2**(2*beta/l)*np.sqrt(n)*(tau/n)**beta/(c*np.sqrt(np.pi*l))
    print(f" c={c} tau={tau:.0e} n={n} I={I:.1f}: sum={tot:.1f} closed={pred:.1f} ratio={tot/pred:.3f} argmax t0/n pred {2**(-1/l):.3f}")
