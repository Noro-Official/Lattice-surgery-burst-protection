import numpy as np
rows=np.loadtxt("events.csv",delimiter=",")
a=np.array(rows);v=np.array([a[a[:,0]==i,2:].mean(0) for i in np.unique(a[:,0])])
print(a.shape,v.shape,v.mean(0))
b=v[:,1]-v[:,3];print(np.quantile(np.random.default_rng(777).choice(b,(20000,len(b))).mean(1),[.025,.975]),sum(b>0))
