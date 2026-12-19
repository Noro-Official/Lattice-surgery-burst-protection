import numpy as np
from scipy.stats import binomtest,beta
for arm in 'BC':
 v=np.load('pilot'+arm+'.npy')
 assert v.shape==(2,3 if arm=='B' else 1,4096,2)
 for j,x in enumerate(v):
    for label,t in zip(['full','cut','control'],x):
        b=t[:,1]; k=b.sum()
        print(arm,['quiet','burst'][j],label,'bit0, bit1, any',t[:,0].sum(),k,t.any(1).sum(),'upper99',beta.ppf(.99,k+1,len(b)-k))
        if label!='full':
            a=x[0,:,1]
            u=int((~a&b).sum());w=int((a&~b).sum())
            print('discordant',u,w,'p',binomtest(u,u+w).pvalue if u+w else 1)
