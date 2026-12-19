from pathlib import Path
import numpy as np,json,math,csv,os
from scipy.optimize import brentq
def chain(q):
    # Optimal complement-pair ambiguity. Exponential in path length.
    a=np.array([1.])
    for p in q:a=np.r_[a*(1-p),a*p]
    return np.minimum(a,a[::-1]).sum()/2
def xor(es):
    return -.5*np.expm1(sum(np.log1p(-2*x) for x in es))
def uniform(d,p):
    return sum(math.comb(d,j)*p**j*(1-p)**(d-j) for j in range(d//2+1,d+1))
def certificate(q_by_path):
    return xor(map(chain,q_by_path))
def records(d):
    M=Path(os.environ['M'])/'results'
    r=json.loads((M/f'm1_equal_duration_d{d}.json').read_text())['event_records']
    return np.array([[[row['arms'][arm][b]['failure_bitmask_counts'] for b in 'ZX'] for arm in sorted(row['arms'])] for row in r])
if __name__=='__main__':
    rng=np.random.default_rng(1412)
    with open('summary.csv','w') as f:
        w=csv.writer(f);w.writerow('d B_Z_bit1 C_Z_bit1 B_Z_only10 C_Z_only10 B_X_any C_X_any B_Z_bit1_rate required_uniform_q background_only_bound envelope_floor_bound net_mask10_fraction low high'.split())
        for d in [9,11,13,15,17]:
            r=records(d); assert r.shape==(256,4,2,4) and np.all(r.sum(-1)==10000)
            np.save(f'counts{d}.npy',r)
            b,c=r[:,1:3].sum(0);rate=b[0,2:].sum()/2560000
            eq=lambda p:xor([uniform(d,p)]*(d+1))
            p=brentq(lambda x:eq(x)-rate,0,.49)
            assert abs(chain([p]*d)-uniform(d,p))<1e-12
            floor=.005*(1-np.exp(-np.arange(2,d+2)/30))
            v=r[:,2]-r[:,1]; m=v[:,0,2];t=v[:,:,1:].sum((1,2))
            i=rng.integers(256,size=(20000,256));z=t[i].sum(1);assert z.min()>0
            row=[d,b[0,2:].sum(),c[0,2:].sum(),b[0,2],c[0,2],b[1,1:].sum(),c[1,1:].sum(),rate,p,eq(.005),certificate([floor]*(d+1)),m.sum()/t.sum(),*np.percentile(m[i].sum(1)/z,[2.5,97.5])]
            w.writerow(row)
