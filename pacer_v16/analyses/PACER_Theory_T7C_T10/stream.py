import itertools,csv
def width(n,m,l):
    # threshold of suffix count, measured relative to latest running parity
    t=n//2;r=n-l;D={}
    for b in range(2):
        for k in ([0] if l==1 and b==0 else ([] if l==1 else range(b,l-1+b))):
            h=t+1-k if b==0 else k+r-t
            h=min(max(h,0),r+1)
            sign=b
            if h==0:h=r+1;sign^=1
            D.setdefault(h,set()).add(sign)
    c=len(D);u=sum(len(v)==1 for v in D.values())
    return 2*c**m-u**m
def brute(n,m,l):
    # evaluate all possible continuations directly from detector streams
    codes=set()
    for prefix in itertools.product(range(1<<(l-1)),repeat=m):
        code=[]
        for suffix in itertools.product(range(1<<(n-l)),repeat=m):
            target=0
            for a,b in zip(prefix,suffix):
                stream=a+(b<<(l-1));state=0;count=0
                for i in range(n-1):
                    state^=(stream>>i)&1;count+=state
                target^=int(count>n//2)
            code.append(target)
        codes.add(tuple(code))
    return len(codes)
for n,m in [(3,3),(5,2),(7,2)]:
 for l in range(1,n+1):assert width(n,m,l)==brute(n,m,l)
with open('stream.csv','w') as f:
 w=csv.writer(f);w.writerow(['tracks','rounds','max_classes','peak_bits','first_peak_prefix','counter_bits'])
 for d in [9,13,15,17]:
    m=d+1
    for n in [d,d+50]:
        a=[width(n,m,i) for i in range(1,n+1)]
        w.writerow([m,n,max(a),(max(a)-1).bit_length(),a.index(max(a))+1,m*(1+n.bit_length())])
