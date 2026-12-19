"""Enumerate ALL linear syndrome quotients on m=2,n=5 via unique RREF kernels."""
import numpy as np, itertools as it, math,csv
def kernels(N,h):
    for piv in it.combinations(range(N),h):
        loc=[(i,j) for i,p in enumerate(piv) for j in range(p+1,N) if j not in piv]
        bits=np.arange(1<<len(loc),dtype=np.int32)
        bases=np.tile(np.array([1<<p for p in piv],dtype=np.int32),(len(bits),1))
        for k,(i,j) in enumerate(loc):bases[:,i]|=((bits>>k)&1)<<j
        for start in range(0,len(bits),128):
            B=bases[start:start+128];K=np.zeros((len(B),1),np.int32)
            for v in B.T:K=np.c_[K,K^v[:,None]]
            yield B,K,np.array([s for s in range(1<<N) if all(not (s>>p&1) for p in piv)])
def maj(n,p):
    return sum(math.comb(n,j)*p**j*(1-p)**(n-j) for j in range((n+1)//2,n+1))
def odd(m,p):return -math.expm1(m*math.log1p(-2*p))/2
def search():
 n=5;m=2;N=m*(n-1);p=.05
 mass=np.zeros((1<<N,2));low=np.full(1<<N,n)
 for f in range(1<<(m*n)):
    w=bin(f).count("1");l=(f^(f>>n))&1
    s=sum((((f^(f>>1))>>(i*n))&15)<<(4*i) for i in range(m))
    mass[s,l]+=p**w*(1-p)**(n*m-w)
    if l:low[s]=min(low[s],w)
 assert np.isclose(mass.sum(),1)
 table=[]
 for k in range(N+1):
    count=good=0; dmax=0;best=1.;worst=0;opt=None
    for B,K,T in kernels(N,N-k):
        count+=len(K);d=low[K].min(1);dmax=max(dmax,max(d));ok=d==n
        if not ok.any():continue
        good+=sum(ok);B=B[ok];K=K[ok]
        r=mass[K[:,:,None]^T].sum(axis=1).min(axis=2).sum(axis=1)
        if r.min()<best:best=r.min();opt=B[r.argmin()].tolist()
        worst=max(worst,r.max())
    assert dmax==min(k+1,n)
    if k==4:assert good==24 and abs(best-maj(n,odd(m,p)))<1e-12 and worst-best<1e-12
    if k==8:assert abs(best-odd(m,maj(n,p)))<1e-12
    table.append([k,count,dmax,good,best if good else '',worst if good else '',opt])
 with open('frontier.csv','w') as out:
    w=csv.writer(out);w.writerow(['rank','all','max_distance','preserving','min_risk','max_risk','optimal_kernel_rows']);w.writerows(table)
 assert sum(x[1] for x in table)==417199
def scale():
 with open('scaling.csv','w') as f:
    w=csv.writer(f);w.writerow(['tracks','rounds','p','raw','min_rank','stream_lower','stream_upper','full','min_rank_risk','ratio'])
    for d in [9,13,15,17]:
        m=d+1
        for n in [d,d+50]:
            t=n//2
            for p in [.005,.05,.1]:
                a=odd(m,maj(n,p));b=maj(n,odd(m,p))
                w.writerow([m,n,p,m*(n-1),n-1,math.ceil(m*math.log2(t)),m*(1+math.ceil(math.log2(n+1))),a,b,b/a])
search();scale()
