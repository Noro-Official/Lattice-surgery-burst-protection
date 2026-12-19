from bounds import *
with open('diagnostic.csv','w') as out:
    w=csv.writer(out); w.writerow(['d','fitted_q_from_C','predicted_B_count','observed_B_count','mask10_drop','other_net_drop'])
    for d in [9,11,13,15,17]:
        r=np.load(f'counts{d}.npy');b,c=r[:,1:3].sum(0)
        rate=c[0,2:].sum()/2560000
        p=brentq(lambda x:xor([uniform(d,x)]*(d+1))-rate,0,.49)
        pred=xor([uniform(d+50,p)]*(d+1))*2560000
        m=c[0,2]-b[0,2]
        w.writerow([d,p,pred,b[0,2:].sum(),m,(c-b)[:,1:].sum()-m])
# Exhaustive likelihood check of XOR formula on two heterogeneous paths
import itertools
q=[.01,.04,.12,.25,.16,.23]
mass={}
for bits in itertools.product([0,1],repeat=6):
    s=tuple(bits[i]^bits[i+1] for i in [0,1,3,4])
    mass.setdefault(s,[0.,0.])[bits[0]^bits[3]]+=math.prod(p if x else 1-p for p,x in zip(q,bits))
assert abs(sum(map(min,mass.values()))-certificate([q[:3],q[3:]]))<1e-14
