"""Items 1+3 in V14's regime: exact required ZZ rounds for q_t = q0 exp(-(t+2)/tau), predictors, crossover, exponents."""
import numpy as np, warnings
warnings.filterwarnings("ignore")
from scipy.optimize import brentq
from core import track_error, parity_risk, profile_power
def prof(n,tau,q0,s=2): t=np.arange(n); return np.minimum(1-2*q0*np.exp(-(t+s)/tau),1-1e-9)
def nexact(m,eps,tau,q0,cap=None):
    lo,hi=1,(cap or int(10*tau))
    while lo<hi:
        mid=(lo+hi)//2
        if parity_risk(track_error(prof(mid,tau,q0)),m)<=eps: hi=mid
        else: lo=mid+1
    return lo
def Ieps(m,eps):
    u=(1-(1-2*eps)**(1/m))/2
    return brentq(lambda I: np.exp(-I)/(2*np.sqrt(np.pi*I))-u,1e-3,200)
def nref(m,eps,tau,q0,cap=5000):
    I=np.cumsum(np.log(np.cosh(np.arctanh(np.minimum(prof(cap,tau,q0),1-1e-15)))))
    return int(np.searchsorted(I,Ieps(m,eps))+1)
def L(m,eps): return np.log(1/(1-(1-2*eps)**(1/m)))
print("== V14 table: exact n_req (refined predictor) [saturated law | fixed-bias law] ==")
for q0 in (0.5,0.3,0.16,0.08):
    b0=1-2*q0*np.exp(-2/30)
    for tau in (21,30,36):
        row=[]
        for d in (9,13,17):
            for eps in (1e-3,1e-6):
                m=d+1; ne=nexact(m,eps,tau,q0); nr=nref(m,eps,tau,q0)
                sat=(6*tau**2*L(m,eps))**(1/3); fb=L(m,eps)/(-0.5*np.log(1-(1-2*q0*np.exp(-2/tau))**2))
                row.append(f"{ne}({nr})[{sat:.0f}|{fb:.0f}]")
        print(f"q0={q0} tau={tau}: "+"  ".join(row),flush=True)
print("columns: d=9 eps1e-3, d=9 eps1e-6, d=13..., d=17...")
print("== item 3 exponents (q0=1/2, power onset, m=26, eps=1e-3): local slope of n_req in tau ==")
for beta,c in ((0.5,0.5),(1,1),(2,1),(4,1)):
    ns={}
    for tau in (1e3,1e4,1e5,1e6):
        cap=int(min(tau*0.99, 5e6)); t=np.arange(cap); b=np.minimum(c*(t/tau)**beta,1-1e-15)
        I=np.cumsum(np.log(np.cosh(np.arctanh(b)))); ns[tau]=np.searchsorted(I,Ieps(26,1e-3))+1
    ex=[np.log(ns[b2]/ns[b1])/np.log(10) for b1,b2 in ((1e3,1e4),(1e4,1e5),(1e5,1e6))]
    print(f"beta={beta}: n_req {[int(v) for v in ns.values()]}  slopes {[round(e,3) for e in ex]}  predicted {2*beta/(2*beta+1):.3f}",flush=True)
