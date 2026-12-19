from test import *
import stim,pymatching,types
Projection=None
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
import sys
# R-test: arms A/B/C, waveforms, both bases; block failure = any tracked observable wrong (V14 endpoint)
# usage: burst_rtest.py d H shots arms waves(W1,W2) bases(ZX) [impacts]
d,H,shots,arms,waves,bases=int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),sys.argv[4],sys.argv[5].split(','),sys.argv[6]
IMP=[int(x) for x in sys.argv[7].split(',')] if len(sys.argv)>7 else list(range(256))
TAG=sys.argv[8] if len(sys.argv)>8 else 'mac'
for arm in arms:
  for basis in bases:
      P=model(d);P['R']=4*d+H+1;L=P['layout']
      names=cn.phases(d,d+1,d+H*(arm=='B'),H*(arm=='C'),d,d)
      s=cn.cnot_circuit(d,basis,names,slots=True).circuit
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
      def match(z):return pymatching.Matching.from_detector_error_model(z.detector_error_model(decompose_errors=True,approximate_disjoint_errors=True),enable_correlations=True)
      mat=match(bg)
      for wi,wave in enumerate(waves):
        for i in IMP:
          ch=w.waveform_channels(P,bank(d)[i],8,wave+'_native')
          z=m.fr.fast_fill(P,C,ft,*ch[:5])
          seed=920000+i+1000*wi+10000*'ABC'.index(arm)+50000*(basis=='X')+100000*d+1000000*H
          D,O,_=m.sx.sample(z,shots,seed,rec,*ch[5:])
          F=mat.decode_batch(D,enable_correlations=True)^O
          print('rtest',d,H,arm,wave,basis,i,shots,int(F.any(1).sum()),int(F[:,1].sum()) if F.shape[1]>1 else -1,TAG,flush=True)
