# Figure for the recovery-time section (V15). Circuit counts: V14 public simulator at f2a3c86.
# Isolated-model curves: exact maximum-likelihood decoding (free-fermion forward filter), soft risk.
import matplotlib.pyplot as p,numpy as np
p.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
blue='#146D85';red='#B85226';gray='#465061';green='#5B8C3A'
f,ax=p.subplots(1,3,figsize=(9.5,2.9),layout='constrained')
x=ax[0];H=np.array([0,5,10,15,20])
x.semilogy(H,[5.676e-2,8.714e-3,7.390e-4,1.223e-4,1.189e-5],'-',color=blue,lw=1.6,label='Theory, seam faults')
x.semilogy(H[:3],[3.647e-2,4.136e-3,1.135e-4],'--',color=green,lw=1.6,label='Theory, no seam faults')
x.semilogy([0,5,10,20],[.1263,.0369,.0082,2.8e-4],'s',color=gray,ms=4.5,label='Circuit, blind matcher')
x.semilogy([0,5,10,20],[.0589,.00916,.00106,6e-5],'o',color=blue,ms=4.5,label='Circuit, informed')
x.semilogy([0,5,10],[.0380,.0041,3.0e-4],'^',color=green,ms=4.5,label='Circuit, informed, seam quiet')
x.axhspan(3e-5,7e-5,color=gray,alpha=.12,lw=0)
x.set_ylim(1e-5,.3);x.set_xlabel('Extra ZZ rounds $H$');x.set_ylabel('Second Z observable error')
x.legend(frameon=False,fontsize=6.8,loc='upper right')
y=ax[1]
q16={9:[(.0553,.0589),(.00925,.0092),(1.05e-3,9.8e-4)],11:[(.0316,.0352),(.00405,.0050),(4.5e-4,5.4e-4)],
 13:[(.0164,.0172),(.00195,.00186),(1.5e-4,2.05e-4)],15:[(.00775,.0093),(8.0e-4,1.04e-3),(5e-5,8e-5)]}
cols={9:blue,11:green,13:red,15:gray}
for d,v in q16.items():
 a=np.array(v);y.loglog(a[:,0],a[:,1],'o',color=cols[d],ms=4.5,label='$q_0=0.16$, $d=%d$'%d)
half=np.array([(.418,.420),(.116,.119),(.0091,.0098),(.395,.4021),(.0702,.0735),(.0025,.0032),(.185,.189),(.0126,.0135),(.088,.092),(.183,.196)])
y.loglog(half[:,0],half[:,1],'D',mfc='none',color=gray,ms=4.5,label=r'$q_0=0.5$, $d=9$, $\tau=30$--$120$')
g=np.geomspace(3e-5,.6,10);y.loglog(g,g,':',color=gray);y.fill_between(g,g/1.3,g*1.3,color=gray,alpha=.1,lw=0)
y.set_xlabel('Predicted failure (no fitted parameter)');y.set_ylabel('Circuit failure, informed matcher');y.legend(frameon=False,fontsize=6.8,loc='upper left')
z=ax[2];tau=np.array([30,60,120,240])
z.loglog(tau,[40,80,155,285],'s-',color=gray,ms=4.5,label='Circuit, blind matcher')
tt=np.array([30,60,120,240,480]);z.loglog(tt,[27,46,76,124,198],'--',color=green,lw=1.6,label='Theory, no seam faults')
z.loglog(tt,40*(tt/30),':',color=gray,lw=1,label=r'$\propto\tau$')
z.loglog(tt,27*(tt/30)**(2/3),':',color=green,lw=1,label=r'$\propto\tau^{2/3}$')
z.set_xticks([30,60,120,240,480]);z.set_xticklabels(['30','60','120','240','480']);z.minorticks_off()
z.set_yticks([20,50,100,200,500]);z.set_yticklabels(['20','50','100','200','500'])
z.set_xlabel(r'Recovery time $\tau$ (rounds)');z.set_ylabel('Extra rounds for failure 0.01');z.legend(frameon=False,fontsize=6.8)
for w,k,l in zip(ax,'abc',['Decoder and seam, $d=9$','Prediction across circuits','Hold against recovery time']):
 w.set_title(k+'   '+l,loc='left',fontsize=10,weight='bold');w.grid(axis='y',alpha=.18)
f.savefig('figs/recovery.pdf')
