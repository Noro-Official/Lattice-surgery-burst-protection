import numpy as np
from scipy.stats import norm
from scipy.special import logsumexp
rng=np.random.default_rng(7)
print("== Thm 7 Step 2 (log domain): -log r_N / log m vs 4(lam-sqrt lam)")
for lam in (1.5,2.25,3.0):
    row=[]
    for m in (10**3,10**5,10**7):
        L=np.log(m); I=lam*L; v=[]
        for _ in range(15):
            S=np.abs(rng.normal(2*I,np.sqrt(2*I),size=m))
            logx=np.log(2.0)-np.logaddexp(0,2*S)          # x_j = 2/(1+e^{2|S|})
            y=-np.exp(logsumexp(logx))                       # sum log(1-x) ~ -sum x (x tiny)
            logr=np.log(0.5)+np.log(-np.expm1(y)) if y>-1e-12 else np.log(0.5*(-np.expm1(y)))
            if y>-1e-12: logr=np.log(0.5)+logsumexp(logx)
            v.append(-logr/L)
        row.append(f"1e{int(np.log10(m))}: {np.median(v):.3f}")
    print(f" lam={lam}: target {4*(lam-np.sqrt(lam)):.3f} | "+"  ".join(row))
print("== Prop 5 in regime I>>1, n=o(tau)")
for (c,tau,I_t) in ((1.0,1e6,10),(1.0,1e6,20),(1.0,1e7,40),(0.5,1e7,20)):
    l=3; n=int((6*tau**2*I_t/c**2)**(1/3)); t=np.arange(n); a=np.arctanh(c*t/tau)
    Ic=np.concatenate([[0],np.cumsum(np.log(np.cosh(a)))]); I=Ic[-1]; Ipre=Ic[1:n]; Ipost=I-Ipre
    P=norm.cdf((2*Ipre-2*Ipost)/np.sqrt(2*Ipre+2*Ipost)); dmg=2*P*(1-P)
    pred=2**(2/3)*np.sqrt(n)*(tau/n)/(c*np.sqrt(np.pi*3))
    print(f" c={c} tau={tau:.0e} n={n} n/tau={n/tau:.3f} I={I:.1f}: ratio={dmg.sum()/pred:.3f} argmax t0/n={np.argmax(dmg)/n:.3f} (pred {2**(-1/3):.3f})")
