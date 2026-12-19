import matplotlib.pyplot as p,numpy as np,math,csv
p.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
d=[9,11,13,15,17];blue='#146D85';red='#B85226';gray='#465061'
a=np.array([np.load('counts%d.npy'%i).sum(0) for i in d])
tot=a[:,:,:,1:].sum((2,3))
assert list(tot[:,1])==[15671,2618,411,62,8]
f,ax=p.subplots(1,3,figsize=(9.5,2.9),layout='constrained')
for j,label,c,s in [(0,'Standard',gray,'s'),(2,'Wait',red,'^'),(1,'Hold',blue,'o')]:
 ax[0].semilogy(d,tot[:,j]/5120000,'-'+s,color=c,label=label,ms=4)
ax[0].legend(frameon=False,fontsize=8);ax[0].set_ylabel('Block failure probability')
r=tot[:,1]/tot[:,2];lo=[.4265,.1783,.03508,.003379,0];hi=[.7562,.6605,.3252,.05253,.01135]
ax[1].axhline(1,color=gray,ls=':')
ax[1].errorbar(d,r,yerr=[r-np.maximum(lo,.00025),hi-r],fmt='o-',capsize=3,color=blue,ms=4)
ax[1].plot(17,.00025,'v',color=blue);ax[1].set_yscale('log');ax[1].set_ylabel('Hold / wait failure ratio')
for j,l,c,s in [(1,'Hold',blue,'o'),(2,'Wait',red,'^')]:
 ax[2].semilogy(d,a[:,j,0,2:].sum(1)/2560000,'-'+s,color=c,ms=4,label=l)
ax[2].set_ylabel('Second Z observable error rate')
for x,k,l in zip(ax,'abc',['Equal time controls','Paired impact intervals','Logical output signature']):
 x.set_title(k+'   '+l,loc='left',fontsize=10,weight='bold');x.set_xticks(d);x.set_xlabel('Code distance');x.grid(axis='y',alpha=.18)
f.savefig('figs/compare.pdf')
f,(x,y)=p.subplots(1,2,figsize=(7.6,2.75),layout='constrained')
q=np.geomspace(.001,.16,100)
E=lambda q:sum(math.comb(9,j)*q**j*(1-q)**(9-j) for j in range(5,10))
Q=lambda q:-np.expm1(10*np.log1p(-2*q))/2
for a,l,c in [(E(Q(q)),'8 bits',red),(Q(E(q)),'80 bits',blue)]:x.loglog(q,a,color=c,lw=2,label=l)
x.set_xlabel('Independent report error probability');x.set_ylabel('Optimal parity error');x.legend(frameon=False);x.set_title('a   Same distance, different risk',loc='left',fontsize=10,weight='bold')
t=list(csv.DictReader(open('frontier.csv')))[4:]
for k,l,c,s in [('max_risk','Worst',red,'s'),('min_risk','Best',blue,'o')]:
 y.plot(range(4,9),[100*float(z[k]) for z in t],'-'+s,color=c,label=l,ms=5)
y.set_xticks(range(4,9));y.set_xlabel('Rank of linear summary');y.set_ylabel('Optimal parity error (%)');y.legend(frameon=False);y.set_title('b   All distance-five summaries',loc='left',fontsize=10,weight='bold')
for z in (x,y):z.grid(axis='y',alpha=.18)
f.savefig('figs/rank.pdf')
