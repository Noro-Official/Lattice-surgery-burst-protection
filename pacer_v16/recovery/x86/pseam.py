import types,stim,os,platform
from circuits import *
class Sink:
    def __init__(self):self.lines=[];self.ids=set()
    def append(self,name,t=(),a=None):
        if name in ['DETECTOR','OBSERVABLE_INCLUDE']: args=['rec[%s]'%i for i in t]
        else:self.ids.update(t);args=list(map(str,t))
        if a is not None:name+='('+','.join(map(str,a if isinstance(a,list) else [a]))+')'
        self.lines.append(name+' '+' '.join(args))
cn.stim=types.SimpleNamespace(Circuit=Sink,target_rec=lambda x:x)
import pymatching
from scipy.stats import beta
import sys
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','code'))
from core import track_error
d,H,shots,seed,t6=int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),float(sys.argv[5]); tau=float(sys.argv[6]) if len(sys.argv)>6 else 30.0; arm=sys.argv[7] if len(sys.argv)>7 else 'B'
for _ in [0]:
    names=cn.phases(d,d+1,d+H*(arm=='B'),H*(arm=='C'),d,d,keep='A')
    cc=cn.cnot_circuit(d,'Z',names)
    s=cc.circuit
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
        if op=='H':lines.append('DEPOLARIZE1(0.0001) '+t)
        if op=='CX':lines.append('DEPOLARIZE2(0.001) '+t)
        if op=='TICK':
            lines.append('DEPOLARIZE1('+('0.002' if idle else '0.0001')+') '+ids)
            idle=False
    c=stim.Circuit('\n'.join(lines))
    import collections
    dem=c.detector_error_model(decompose_errors=False,flatten_loops=True)
    # measurement index -> qubit
    mq=[];det=[]
    for inst in c.flattened():
        nm=inst.name
        if nm in ('M','MR','MX','MY','MRX'):
            mq+= [t.value for t in inst.targets_copy()]
        elif nm=='DETECTOR':
            det.append(frozenset(mq[len(mq)+t.value] for t in inst.targets_copy()))
    a=list(cc.records['a']); anc=[mq[i] for i in a]
    xs={q:cc.layout.coordinates[q][0] for q in anc}; order=sorted(anc,key=lambda q:xs[q]); pos={q:i for i,q in enumerate(order)}
    # detector -> (track, round index) for single-ancilla track detectors
    cnt=collections.Counter(); trk={}
    for k,qs in enumerate(det):
        if len(qs)==1 and next(iter(qs)) in pos:
            q=next(iter(qs)); trk[k]=(pos[q],cnt[q]); cnt[q]+=1
    ntr=len(order); rounds=max(cnt.values())
    exact=collections.defaultdict(float); sub=collections.defaultdict(float); diag=collections.defaultdict(float); single=collections.defaultdict(float)
    for e in dem:
        if e.type!='error': continue
        p=e.args_copy()[0]; D=[t.val for t in e.targets_copy() if t.is_relative_detector_id()]
        T=[trk[x] for x in D if x in trk]
        if len(T)==2:
            (i1,r1),(i2,r2)=sorted(T)
            if abs(i1-i2)==1 and r1==r2:
                sub[(i1,r1)]+=p
                if len(D)==2: exact[(i1,r1)]+=p
            elif abs(i1-i2)==1: diag[(i1,r1,r2)]+=p
        if len(T)==1: single[T[0]]+=p
    import numpy as np
    def summ(dct):
        v=np.array(list(dct.values())); return 'sum=%.4g per(pair,round) mean=%.4g median=%.4g n=%d'%(v.sum(),v.sum()/((ntr-1)*rounds),np.median(v),len(v)) if len(v) else 'none'
    print('d',d,'H',H,'tracks',ntr,'track-det rounds',rounds,'ndet',len(det))
    print('exact adjacent same-round pair:',summ(exact))
    print('adjacent same-round (other dets allowed):',summ(sub))
    print('adjacent different-round:',summ(diag))
    print('single-track (readout-like) per track-round mean: %.4g'%(sum(single.values())/(ntr*rounds)))
    # per round profile of exact pairs (sum over pairs)
    pr=collections.defaultdict(float)
    for (i,r),p in sub.items(): pr[r]+=p
    print('per-round sum over pairs (other dets allowed):',' '.join('%.3g'%pr[r] for r in range(rounds)))
    sys.exit()
