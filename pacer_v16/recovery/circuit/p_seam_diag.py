# Text construction for crosschecking the Stim emission of build6
import types,stim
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
sys.path.insert(0,'../model')
from core import track_error
d=int(sys.argv[1]);H=int(sys.argv[2]);arm='B'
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

    nm=c.num_measurements
    conv=c.compile_m2d_converter(skip_reference_sample=True)
    def synd(rec):
        x=np.zeros((1,nm),bool); x[0,rec]=1
        return set(np.flatnonzero(conv.convert(measurements=x,separate_observables=True)[0][0]))
    # record indices of track j in each zz round
    rounds=[];n=0
    for op in c:
        if op.name=='MR': rounds.append((n,op.num_measurements))
        n+=op.num_measurements
    zz=[rounds[i] for i,v in enumerate(names) if v=='zz']
    paths=[[u+j-zz[0][0] for u,_ in zz] for j in cc.records['a']]
    m=len(paths); T=len(zz)
    det={}  # detector -> (track, k) for k=1..T-1 (between round k-1 and k)
    for j,p in enumerate(paths):
        S=[synd(r) for r in p]
        for k in range(1,T):
            inter=S[k-1]&S[k]
            assert len(inter)==1, (j,k,len(inter))
            det[inter.pop()]=(j,k)
    dem=c.detector_error_model(decompose_errors=False,approximate_disjoint_errors=True)
    from collections import defaultdict
    pair=defaultdict(float); pair_clean=defaultdict(float); single=0.0; other=0.0
    for inst in dem.flattened():
        if inst.type!='error': continue
        pr=inst.args_copy()[0]
        ds=[t.val for t in inst.targets_copy() if t.is_relative_detector_id()]
        tr=[det[x] for x in ds if x in det]
        if len(tr)==2 and tr[0][1]==tr[1][1] and abs(tr[0][0]-tr[1][0])==1:
            pair[tr[0][1]]+=pr
            if len(ds)==2: pair_clean[tr[0][1]]+=pr
    from collections import Counter
    cnt=Counter(); pw=defaultdict(float)
    for inst in dem.flattened():
        if inst.type!='error': continue
        pr=inst.args_copy()[0]
        ds=[t.val for t in inst.targets_copy() if t.is_relative_detector_id()]
        tr=sorted(det[x] for x in ds if x in det)
        if len(tr)>=2:
            key=(len(tr),)+tuple((b[0]-tr[0][0],b[1]-tr[0][1]) for b in tr[1:])+(len(ds)-len(tr),)
            cnt[key]+=1; pw[key]+=pr
    for k,v in sorted(pw.items(),key=lambda x:-x[1])[:12]: print(k,cnt[k],f"{v:.4g}")
    print("track-detector count",len(det),"rounds",T,"tracks",m)
