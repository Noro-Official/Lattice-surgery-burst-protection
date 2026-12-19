"""Thm 6 with seam faults: protect every w-th seam edge (segments of w tracks). Usage: m tau p shots seed w"""
import sys, warnings, json, numpy as np
warnings.filterwarnings("ignore")
from fflayer import simulate_layer
from core import profile_exp, track_error, parity_risk
m,tau,p,shots,seed,w=int(sys.argv[1]),int(sys.argv[2]),float(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5]),int(sys.argv[6])
prot=np.array([(e % w)==w-1 for e in range(m-1)])
lo,hi=2,3*tau
while lo<hi:
    mid=(lo+hi)//2
    if parity_risk(track_error(profile_exp(mid,tau)),m)<=0.02: hi=mid
    else: lo=mid+1
n0=lo; nmax=int(n0*1.05+2.6*np.sqrt(p)*tau)+10
cps=sorted(set(np.linspace(int(0.9*n0),nmax,22).astype(int)))
o=simulate_layer(m,profile_exp(nmax,tau),p,shots,cps,np.random.default_rng(seed),protect=prot)
R0={n:parity_risk(track_error(profile_exp(n,tau)),m) for n in cps}
json.dump({"m":m,"tau":tau,"p":p,"w":w,"protected":int(prot.sum()),"n0":n0,"data":{str(n):[o[n][0],o[n][1],R0[n]] for n in cps}},open(f"protect_{m}_{tau}_{p:g}_w{w}.json","w"))
print(m,tau,p,"w",w,"protected",int(prot.sum()),flush=True)
