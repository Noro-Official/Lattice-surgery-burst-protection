# Optimal stopping with seam pair faults (B item 5, seam variant). Exact HMM over 2^m track states.
# Tracks i=0..m-1 hold parity a_i; each round adjacent pairs flip w.p. ps (seam data fault); each report
# flips w.p. q_t = qb (+) q0 exp(-(t+2)/tau). Target = XOR(a) (invariant under pair flips).
# usage: seamstop.py d q0 ps shots seed  -> prints loss table for c in (1e-6,1e-5,1e-4)
import sys, numpy as np
d,q0,ps,shots,seed=int(sys.argv[1]),float(sys.argv[2]),float(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5])
qb=float(sys.argv[6]) if len(sys.argv)>6 else 0.0091
tau=30; m=d+1; Hmax=100; N=d+Hmax
t=np.arange(N); q6=q0*np.exp(-(t+2)/tau); q=qb+q6-2*qb*q6
S=1<<m; st=np.arange(S); pop=np.array([bin(x).count('1') for x in st]); par=pop&1
rng=np.random.default_rng(seed)
a=rng.integers(0,2,(shots,m)); truth=a.sum(1)&1
w=1<<np.arange(m)
P=np.full((shots,S),1.0/S)
risk=np.zeros((shots,N)); err=np.zeros((shots,N),bool)
masks=[(1<<j)|(1<<(j+1)) for j in range(m-1)]
for r in range(N):
    if r>0 and ps>0:
        fl=rng.random((shots,m-1))<ps
        for j in range(m-1):
            a[fl[:,j],j]^=1; a[fl[:,j],j+1]^=1
            P=(1-ps)*P+ps*P[:,st^masks[j]]
    obs=a^(rng.random((shots,m))<q[r]); o=obs@w
    k=pop[(st[None,:]^o[:,None])]
    L=np.exp(k*np.log(q[r])+(m-k)*np.log1p(-q[r]))
    P*=L; P/=P.sum(1,keepdims=True)
    p1=P[:,par==1].sum(1); risk[:,r]=np.minimum(p1,1-p1); err[:,r]=((p1>0.5).astype(int)!=truth)|((p1==0.5)&(rng.random(shots)<.5))
print(f"d={d} q0={q0} ps={ps} qb={qb} shots={shots}  RB-estimator; check E[risk] vs MC at H=0,10: {Rk[:,0].mean() if False else risk[:,d-1].mean():.3e}/{err[:,d-1].mean():.3e} {risk[:,d+9].mean():.3e}/{err[:,d+9].mean():.3e}")
H=np.arange(Hmax+1); Rk=risk[:,d-1:]; E=Rk.mean(0)  # Rao-Blackwellised: E[posterior risk] = error prob
Emc=err[:,d-1:].mean(0)
for c in (1e-6,1e-5,1e-4):
    fx=E+c*H; hb=int(fx.argmin())
    out=[f"fixed0 {fx[0]:.3e}",f"fixed50 {fx[50]:.3e}",f"best_fixed(H={hb}) {fx[hb]:.3e}"]
    for kap in (c,3*c,10*c):
        stop=np.argmax(Rk<=kap,axis=1); never=~(Rk<=kap).any(1); stop[never]=Hmax
        loss=Rk[np.arange(shots),stop]+c*stop
        out.append(f"thr{kap/c:g}c {loss.mean():.3e} (meanH {stop.mean():.1f}, +-{loss.std()/np.sqrt(shots):.1e})")
    print(f"  c={c:g}: "+" | ".join(out),flush=True)
