from bank14 import *
from src.physics import pacer_qp_bridge_v1 as qp
from scipy.integrate import solve_ivp
p=qp.BridgeParameters();dt=p.cycle_time_s
assert np.isclose(dt,1.1e-6,atol=1e-15)
def run(d):
 a=np.load('native%d.npz'%d); t=a['time_s'];g=a['source_rate']
 n=3*d+53;mid=(np.arange(n)+.5)*dt;v,weights=np.polynomial.legendre.leggauss(16)
 windows=[dt,p.tau_data_standard_s,p.tau_anc_standard_s]
 nodes=(mid[None,:,None]+np.array(windows)[:,None,None]*v/2).ravel()
 def solve(div):
    out=np.zeros((len(nodes),g.shape[1]));y=np.zeros(g.shape[1])
    for j,h in enumerate(np.diff(t)):
        if t[j]>max(nodes):break
        u=t[j];slope=(g[j+1]-g[j])/h
        sol=solve_ivp(lambda z,x:g[j]+(z-u)*slope-p.recombination_hz*x*x-p.trapping_hz*x,(u,t[j+1]),y,method='DOP853',atol=1e-15,rtol=1e-9,max_step=h/div,dense_output=True)
        assert sol.success
        y=sol.y[:,-1];k=(nodes>=u)&(nodes<t[j+1])
        if k.any():out[k]=sol.sol(nodes[k]).T
    assert np.isfinite(out).all() and out.min()>=0
    return out.reshape(3,n,16,-1)
 x=solve(1);y=solve(2);err=np.max(abs(x-y))/y.max()
 L=model(d)['layout'];nd=len(L.data_ids)
 gaps=np.asarray(m.p.design(d,np.arange(len(L.site_ids))>=nd)['gaps'])
 def avg(z):return np.einsum('ijk,j->ik',z,weights/2)
 down=np.zeros_like(avg(x[0]));up=down.copy();coef=np.zeros_like(gaps,dtype=float)
 for gap in np.unique(gaps):
    pl=qp.Platform('gap',float(gap),'standard');mask=gaps==gap
    rates=qp.tunnelling_rates_for_times(nodes[:16*n],p,pl)
    for arr,r in zip([down,up],rates):arr[:,mask]=avg(x[0][:,:,mask]*r.reshape(n,16,1))
    coef[mask]=-p.qubit_frequency_hz*qp.frequency_shift_coefficient(p,pl)
 pa=[qp.twirled_pauli(down+up,np.sin(np.pi*h*coef*avg(xx))**2,dt) for xx,h in zip(x[1:],windows[1:])]
 ch=qp.EventChannels(mid,avg(x[0]),coef*avg(x[0]),down,*pa)
 gd,gu=m.pc.rm.rates_from_event_channels(ch,slice(0,n),nd,dt)
 pr=m.p.adapter().probabilities(gd,gu)
 assert all(np.isfinite(z).all() and z.min()>=0 and z.max()<=1 for z in [*pa,*pr.values()])
 np.savez_compressed('channels%d.npz'%d,mid=mid,down=down,up=up,data=pa[0],ancilla=pa[1],**pr)
 print(d,err,x.min(),gd.max(),gu.max(),flush=True)
for d in [9,13,15]:run(d)
