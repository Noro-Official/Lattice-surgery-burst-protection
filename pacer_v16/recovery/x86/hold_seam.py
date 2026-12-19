import sys,os
for _a in [a for a in sys.argv[1:] if '=' in a]:
    k,v=_a.split('=',1); os.environ[k]=v; sys.argv.remove(_a)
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
    SC=float(os.environ.get('SEAM_SCALE','1')); SET=os.environ.get('SEAM_SET','row'); INF=os.environ.get('INFORMED','0')=='1'
    L=cc.layout; hi=2*d-1
    if SET=='row': seam=set(L.patches['seam_zz'])
    else: seam={q for q in L.data_ids if L.coordinates[q][1] in (hi,hi+2,hi+4) and 1<=L.coordinates[q][0]<=hi}
    if SC!=1:
        new=[]
        for l in lines:
            op,_,t=l.partition(' ')
            if op.startswith('DEPOLARIZE1(') or op.startswith('DEPOLARIZE2('):
                p0=float(op[op.index('(')+1:-1]); q=t.split()
                if op.startswith('DEPOLARIZE1('): grp=[[x] for x in q]
                else: grp=[q[i:i+2] for i in range(0,len(q),2)]
                A=[g for g in grp if not any(int(x) in seam for x in g)]; B=[g for g in grp if any(int(x) in seam for x in g)]
                nm=op[:op.index('(')]
                if A: new.append('%s(%s) '%(nm,p0)+' '.join(x for g in A for x in g))
                if B and SC>0: new.append('%s(%s) '%(nm,min(p0*SC,0.75 if nm=='DEPOLARIZE1' else 15/16))+' '.join(x for g in B for x in g))
            else: new.append(l)
        lines=new
    c=stim.Circuit('\n'.join(lines))
    m=pymatching.Matching.from_detector_error_model(c.detector_error_model(decompose_errors=True,approximate_disjoint_errors=True),enable_correlations=True)
    n=r=0; tab=[];p=t6*np.exp(-(np.arange(d+H)+2)/tau)
    for l in lines:
        op,*q=l.split()
        if op=='MR':
            if names[r]=='zz':
                if r==d+1: ix=np.array(cc.records['a'])-n
                assert len(ix)==d+1 and min(ix)>=0 and max(ix)<len(q)
                tab.append('X_ERROR(%s) '%p[r-d-1]+' '.join(q[i] for i in ix))
            r+=1
        if op in ('M','MR','MX'):n+=len(q)
        tab.append(l)
    assert r==len(names)
    if INF: m=pymatching.Matching.from_detector_error_model(stim.Circuit('\n'.join(tab)).detector_error_model(decompose_errors=True,approximate_disjoint_errors=True),enable_correlations=True)
    smp=stim.Circuit('\n'.join(tab)).compile_detector_sampler(seed=seed); k=0; left=shots
    while left>0:
        b=min(left,int(os.environ.get('CHUNK','5000'))); left-=b
        D,O=smp.sample(shots=b,separate_observables=True)
        k+=int((m.decode_batch(D,enable_correlations=True)^O)[:,1].sum()); del D,O
    e=track_error(1-2*p[:d+H*(arm=='B')]) if t6>0 else 0.0
    R=(1-(1-2*e)**(d+1))/2
    print(d,H,t6,tau,arm,shots,k,beta.ppf(1-.05,k+1,shots-k),R,'seed=%d'%seed,'scale=%g'%SC,'set=%s'%SET,'inf=%d'%INF,'nseam=%d'%len(seam),'win-x86',flush=True)
