from bank14 import *
from src.physics import pacer_qp_bridge_v1 as qp
import hashlib
T=Path(os.environ['T'])
a=json.load(open(T/'M2A_W4_NATIVE_TRACE_METHODOLOGY_FREEZE.json'))
p=qp.BridgeParameters()
assert hashlib.sha256(Path(qp.__file__).read_bytes()).hexdigest()==a['dependencies']['pacer_qp_bridge_v1.py']['sha256']
for d in [9,13,15]:
 b=w.load_event_bank_artifact(json.load(open(T/'results/m2a_waveforms_preflight.json')),d)
 g=m.p.cw.geometry(d); L=g['chip'][0]; pos=g['pos']; src=b['xy']
 assert np.array_equal(b['site_ids'],g['layout'].site_ids) and np.array_equal(b['site_ids'],model(d)['layout'].site_ids)
 assert min(pos.min(),src.min())>=0 and max(pos.max(),src.max())<L
 args=(qp.ChipGeometry(L,.2),p,None)
 t,r=qp.time_resolved_phonon_density(*args,src[0],pos,base_loss_hz=.5*p.flipchip_loss_hz,stages=a['native_trace_method']['solver_stages_s_steps'])
 ref=qp.integrated_phonon_delivery(*args,src[:1],pos,base_loss_hz=.5*p.flipchip_loss_hz)[0]
 u=np.trapezoid(r,t,axis=0)
 assert np.isfinite(r).all() and r.min()>=0 and u.sum()>0
 gen=r*(b['x0'][0].sum()/u.sum())
 np.savez_compressed('native%d.npz'%d,time_s=t,source_rate=gen,site=b['site_ids'],reference=ref,integral=u)
 print(d,t[-1],len(t),abs(u-ref).sum()/ref.sum(),np.trapezoid(gen,t,axis=0).sum()/b['x0'][0].sum(),flush=True)
