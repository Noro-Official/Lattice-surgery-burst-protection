import re, glob, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
eps=0.02; L=np.log(1/(2*eps))
rows={}
for f in glob.glob("grid2.out"):
    for l in open(f):
        m=re.search(r"m=(\d+) p=([\d.]+) tau=(\d+) n_faultfree=(\S+) n_faults=(\S+)",l)
        if not m or m.group(5)=="None": continue
        mm,p,tau=int(m.group(1)),float(m.group(2)),float(m.group(3))
        rows[(mm,p,tau)]=(float(m.group(4)),float(m.group(5)))
conv={}
for l in open("genie.out"):
    m=re.search(r"tau=(\d+) p=([\d.]+) eps=\S+ genie_converse_n=(\d+)",l)
    if m: conv[(float(m.group(2)),float(m.group(1)))]=int(m.group(3))
kap={2:6.541e-2,3:1.376e-2,4:2.906e-3,6:1.298e-4,8:None}
cols={2:"#1f4e79",3:"#2e86c1",4:"#16a085",6:"#d68910",8:"#c0392b"}
fig,ax=plt.subplots(1,2,figsize=(7.2,3.1))
Lg=np.geomspace(0.05,2000,200)
ax[0].plot(Lg,(6/Lg)**(1/3),"k--",lw=1,label=r"fault-free $(6/\Lambda)^{1/3}$")
ax[0].plot(Lg,(10/Lg)**(1/5),"k-",lw=1.2,label=r"converse $(10/\Lambda)^{1/5}$")
ax[0].plot(Lg,(5/(kap[2]*Lg))**(1/5),color=cols[2],ls=":",lw=1,label=r"window bound, $m=2$")
for (mm,p,tau),(n0,n) in sorted(rows.items()):
    Lam=p**1.5*tau/L; X=n/(np.sqrt(p)*tau)
    mk={0.01:"s",0.02:"^",0.05:"o"}[p]
    ax[0].plot(Lam,X,mk,color=cols.get(mm,"gray"),ms=4,mfc="none" if p!=0.05 else cols.get(mm,"gray"))
for (p,tau),n in conv.items():
    ax[0].plot(p**1.5*tau/L,n/(np.sqrt(p)*tau),"kx",ms=4)
ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_xlabel(r"$\Lambda=p^{3/2}\tau/(cL)$"); ax[0].set_ylabel(r"$X=c\,n_{\min}/(\sqrt{p}\,\tau)$")
ax[0].legend(fontsize=6,frameon=False,loc="lower left"); ax[0].set_title("(a)",loc="left",fontsize=9)
for mm in sorted(set(k[0] for k in rows)):
    pts=sorted((tau,n) for (m2,p,tau),(n0,n) in rows.items() if m2==mm and p==0.05)
    if len(pts)<2: continue
    t,n=np.array(pts).T; ax[1].plot(t,n,"o-",color=cols.get(mm,"gray"),ms=3,lw=1,label=f"$m={mm}$")
t0=np.array(sorted(set(tau for (m2,p,tau) in rows if p==0.05)))
ff=[rows[(2,0.05,t)][0] for t in t0 if (2,0.05,t) in rows]
ax[1].plot([t for t in t0 if (2,0.05,t) in rows],ff,"k--",lw=1,label="fault-free")
ct=sorted(conv.items()); ax[1].plot([k[1] for k,_ in ct],[v for _,v in ct],"kx-",lw=0.8,ms=4,label="converse")
ax[1].set_xscale("log"); ax[1].set_yscale("log"); ax[1].set_xlabel(r"$\tau$"); ax[1].set_ylabel(r"$n_{\min}$ at $p=0.05$, $\varepsilon=0.02$")
ax[1].legend(fontsize=6,frameon=False); ax[1].set_title("(b)",loc="left",fontsize=9)
plt.tight_layout(); plt.savefig("scaling.pdf"); print(len(rows),"ML points")
