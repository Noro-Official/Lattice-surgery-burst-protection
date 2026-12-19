# Nonperiodicity witnesses. The sign of a weighted sum after toggling a coordinate
# must reverse when the signed sum of all other coordinates lies inside its weight.
import numpy as np,json,math
from itertools import product
from decimal import Decimal,getcontext
getcontext().prec=65
cert=[]
for d in [9,13,15,17]:
 for n in [d,d+50]:
    q=[Decimal('.16')*(-Decimal(i+2)/30).exp() for i in range(n)]
    w=[((1-x)/x).ln() for x in q]
    witnesses=[]
    for j in range(n):
        ids=[i for i in reversed(range(n)) if i!=j];s=[0]*n;v=0
        for i in ids:s[i]=1 if v<=0 else -1;v+=s[i]*w[i]
        if abs(v)>=w[j]:
            for i in ids:
                for k in ids:
                    if i!=k and abs(v-2*s[i]*w[i]-2*s[k]*w[k])<w[j]:
                        v-=2*s[i]*w[i]+2*s[k]*w[k];s[i]*=-1;s[k]*=-1;break
                if abs(v)<w[j]:break
        assert abs(v)<w[j]
        witnesses.append(dict(j=j,sign=s,margin=float(w[j]-abs(v))))
    # separating witnesses for all mixed translations even with possible ties:
    # first-order Fourier argument applies to a strict threshold; ties excluded analytically in report
    cert.append(dict(d=d,n=n,witnesses=witnesses))
    print(d,n,min(x['margin'] for x in witnesses))
json.dump(cert,open('essential.json','w'))
