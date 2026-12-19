from bank14 import *
import stim,pymatching,types
from controls import Projection
cn=m.cn
class Sink:
    def __init__(self):self.lines=[];self.ids=set()
    def append(self,name,t=(),a=None):
        if name in ['DETECTOR','OBSERVABLE_INCLUDE']: args=['rec[%s]'%i for i in t]
        else:self.ids.update(t);args=list(map(str,t))
        if a is not None:name+='('+','.join(map(str,a if isinstance(a,list) else [a]))+')'
        self.lines.append(name+' '+' '.join(args))
cn.stim=types.SimpleNamespace(Circuit=Sink,target_rec=lambda x:x)
cn.ls._slot=lambda c,k,q:c.lines.append('PAULI_CHANNEL_1['+k+'](0,0,0) '+' '.join(map(str,q)))
d=9
for arm in 'C':
    P=model(d);L=P['layout']
    names=cn.phases(d,d+1,d+50*(arm=='B'),50*(arm=='C'),d,d)
    s=cn.cnot_circuit(d,'Z',names,slots=True).circuit
    lines=[]; idle=False;ids=' '.join(map(str,sorted(s.ids)))
    merged=[]
    for line in s.lines:
        op=line.split()[0]
        if op in ('R','RX','M','MX','MR','CX','H') and merged and merged[-1].startswith(op+' '):
            merged[-1]+=' '+line.partition(' ')[2]
        else:merged.append(line)
    for line in merged:
        op,_,t=line.partition(' ')
        if op in ['MR','M','MX']:lines.append(('Z' if op=='MX' else 'X')+'_ERROR(0.005) '+t)
        lines.append(line)
        if op in ['MR','M','MX']:idle=True
        if op in ['R','MR','RX']:lines.append(('Z' if op=='RX' else 'X')+'_ERROR(0.002) '+t)
        if op=='MR':lines.append('PAULI_CHANNEL_1[anc_post_reset](0,0,0) '+t)
        if op=='H':lines.append('DEPOLARIZE1(0.0001) '+t)
        if op=='CX':lines.append('DEPOLARIZE2(0.001) '+t)
        if op=='TICK':
            lines.append('DEPOLARIZE1('+('0.002' if idle else '0.0001')+') '+ids)
            idle=False
    c=stim.Circuit('\n'.join(lines))
    P['chunks'],P['groups'],rid=m.pc.split_rounds(c)
    C={'T':m.fc.slot_table(P['groups'],rid,L,P['R'])}
    ft=m.fr.fill_tables(P,C);rec=m.sx.record_map(c,L)
    bg=sum(P['chunks'],stim.Circuit())
    vs=[0,1,3,4] if arm=='B' else [0]
    if arm=='B':assert bg==stim.Circuit.from_file('9.stim')
    def match(z):return pymatching.Matching.from_detector_error_model(z.detector_error_model(decompose_errors=True,approximate_disjoint_errors=True),enable_correlations=True)
    mats=[(None,match(bg))]
    for v in vs[1:]:
        f=Projection(d,v);mats.append((f,match(f.project(bg))))
    ix=[i for i,q in enumerate(L.ancilla_ids) if L.region[q]=='seam_zz']
    rr,aa,tt=rec
    select=np.array([[rr[(aa==a)&(tt==t)].item() for t in range(10,19)] for a in ix])
    conv=bg.compile_m2d_converter(skip_reference_sample=True)
    x=np.zeros((10,bg.num_measurements),bool)
    for j,row in enumerate(select):x[j,row]=True
    D,O=conv.convert(measurements=x,separate_observables=True)
    assert not D.any() and O[:,1].all()
    for i in [79]:
        ch=w.waveform_channels(P,fresh(d)[i],8,'W1_native')
        z=m.fr.fast_fill(P,C,ft,*ch[:5])
        raw=z.compile_sampler(seed=1298315).sample(8192)[:,select]
        q0,q1=[u[10:19,ix].T for u in ch[-2:]]
        risks=[]
        for j in range(10):
            bits=((np.arange(512)[:,None]>>np.arange(9))&1).astype(bool)
            prob=np.where(bits,q1[j],q0[j])
            from scipy.special import logsumexp
            import scipy.special
            l=np.einsum('ij,kj->ik',np.log(prob),bits)+np.einsum('ij,kj->ik',np.log1p(-prob),1-bits)
            e=np.exp(logsumexp(np.minimum(l,l[:,::-1]),axis=1))/2
            risks.append(e[raw[:,j].astype(int)@(2**np.arange(9))])
        a=(1-np.prod(1-2*np.array(risks),axis=0))/2
        print(np.max(abs(a-np.load('confirmrisk79.npy'))))
        assert np.allclose(a,np.load('confirmrisk79.npy'),rtol=0,atol=1e-12)
