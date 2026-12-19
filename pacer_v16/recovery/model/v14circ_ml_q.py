"""Exact ML (seam faults) hard/soft risk for q_t=q0 exp(-(t+2)/tau) with background readout bg. Usage: d p bg q0 tau shots seed H1,H2,..."""
import sys, warnings, numpy as np
warnings.filterwarnings("ignore")
from fflayer import simulate_layer
d,p,bg,q0,tau,shots,seed=int(sys.argv[1]),float(sys.argv[2]),float(sys.argv[3]),float(sys.argv[4]),float(sys.argv[5]),int(sys.argv[6]),int(sys.argv[7])
Hs=[int(x) for x in sys.argv[8].split(',')]; m=d+1
q=q0*np.exp(-(np.arange(d+max(Hs)+1)+2)/tau); b=(1-2*q)*(1-2*bg)
o=simulate_layer(m,b,p,shots,[d+h for h in Hs],np.random.default_rng(seed))
print(d,p,bg,q0,tau,*[f"{h}:{o[d+h][0]:.3e}/{o[d+h][1]:.3e}" for h in Hs],flush=True)
