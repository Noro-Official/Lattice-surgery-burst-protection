"""Part I Thm 7 with hidden seam faults: posterior-threshold stopping vs best fixed hold, exact ML (free fermions).
Usage: m tau p shots alpha seed nmax"""
import sys, warnings, json, numpy as np
warnings.filterwarnings("ignore")
from fflayer import layer
from ffdecoder import init_cov, repurify, log_overlap
from core import profile_exp
m,tau,p,shots,alpha,seed,nmax=int(sys.argv[1]),int(sys.argv[2]),float(sys.argv[3]),int(sys.argv[4]),float(sys.argv[5]),int(sys.argv[6]),int(sys.argv[7])
eps=m**(-alpha); rng=np.random.default_rng(seed)
b=profile_exp(nmax,tau); q=(1-b)/2; a=np.arctanh(np.minimum(b,1-1e-12))
K=np.arctanh(p/(1-p)) if p>0 else 0.0
ea=np.arange(m)*2; eb=ea+1; ta=np.arange(m-1)*2+1; tb=ta+1
x=rng.integers(0,2,(shots,m)); truth=x.sum(1)%2
Ms={s:init_cov(m,s,shots) for s in (1,-1)}; M0={s:init_cov(m,s,1)[0] for s in (1,-1)}; Ls={s:np.zeros(shots) for s in (1,-1)}
T=np.full(shots,-1); errT=np.zeros(shots); rT=np.zeros(shots); Rcurve=[]
for t in range(nmax):
    r=x^(rng.random((shots,m))<q[t]).astype(int)
    if q[t]<0.5:
        th=-a[t]*(1-2*r)
        for s in (1,-1): Ms[s]=layer(Ms[s],Ls[s],ea,eb,th)
    lz={s:log_overlap(M0[s],Ms[s],Ls[s],m) for s in (1,-1)}
    podd=1/(1+np.exp(np.clip(lz[1]-lz[-1],-700,700))); risk=np.minimum(podd,1-podd)
    Rcurve.append(float(risk.mean()))
    new=(T<0)&(risk<=eps)
    T[new]=t+1; rT[new]=risk[new]; errT[new]=((podd[new]>0.5)!=truth[new])
    if t<nmax-1 and p>0:
        for s in (1,-1): Ms[s]=layer(Ms[s],Ls[s],ta,tb,np.full((shots,m-1),-K))
        fire=rng.random((shots,m-1))<p; fl=np.zeros((shots,m),int); fl[:,:-1]^=fire; fl[:,1:]^=fire; x^=fl
    if (t+1)%25==0:
        for s in (1,-1): Ms[s]=repurify(Ms[s])
R=np.array(Rcurve); nfix=int(np.argmax(R<=eps))+1 if (R<=eps).any() else None
stopped=T>0
out=dict(m=m,tau=tau,p=p,shots=shots,alpha=alpha,eps=eps,nfix=nfix,ET=float(T[stopped].mean()),se=float(T[stopped].std()/np.sqrt(stopped.sum())),
         unstopped=int((~stopped).sum()),mean_rT=float(rT[stopped].mean()),hard_err=float(errT[stopped].mean()),R=Rcurve)
json.dump(out,open(f"adapt_{m}_{tau}_{p:g}_{seed}.json","w"))
print(m,tau,p,"eps",f"{eps:.1e}","n_fixed",nfix,"E[T]",round(out["ET"],1),"+-",round(out["se"],1),"ratio",round(out["ET"]/nfix,3) if nfix else None,
      "unstopped",out["unstopped"],"mean r_T",f"{out['mean_rT']:.2e}","hard err",f"{out['hard_err']:.2e}",flush=True)
