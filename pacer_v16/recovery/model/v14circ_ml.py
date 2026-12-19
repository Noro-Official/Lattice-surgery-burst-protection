"""Exact ML (seam faults) risk vs n for V14 T6 profile incl. background readout; prints R(n) for n=d..d+50. Usage: d p bg shots seed"""
import sys, warnings, json, numpy as np
warnings.filterwarnings("ignore")
from fflayer import simulate_layer
d,p,bg,shots,seed=int(sys.argv[1]),float(sys.argv[2]),float(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5]); m=d+1
q=.16*np.exp(-(np.arange(d+51)+2)/30); b=(1-2*q)*(1-2*bg)
cps=[d+h for h in (0,5,10,15,20,30,50)]
o=simulate_layer(m,b,p,shots,cps,np.random.default_rng(seed))
print(d,p,bg,*[f"{h}:{o[d+h][0]:.3e}/{o[d+h][1]:.3e}" for h in (0,5,10,15,20,30,50)],flush=True)
