from bank14 import fresh
from test import *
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
for arm in os.environ['ARM']:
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
    for v in []:
        f=Projection(d,v);mats.append((f,match(f.project(bg))))
    for j,wave in enumerate(['W1_native','W2_native','W3_peak_matched_to_W1','W3_integrated_channel_mass_matched_to_W1']):
        if j:break
        for k,(i,scale) in enumerate([(42,.63),(42,1.27),(108,.63),(108,1.27)]):
            ch=w.waveform_channels(P,scale*fresh(d)[i],8,wave)
            z=m.fr.fast_fill(P,C,ft,*ch[:5])
            D,O,_=m.sx.sample(z,512,852100+k+10*(arm=="C"),rec,*ch[5:])
            print(arm,scale,i,*[int((mat.decode_batch(f.transform(D) if f else D,enable_correlations=True)^O)[:,1].sum()) for f,mat in mats[:1 if j else 4]],flush=True)
