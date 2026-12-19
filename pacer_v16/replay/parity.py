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
cn.ls.stim=types.SimpleNamespace(Circuit=Sink,target_rec=lambda x:x)
import pymatching
from scipy.stats import beta
for d in [5,7,11]:
    names=cn.phases(d,d+1,d+50,0,d,d,keep='A')
    cc=cn.ls.surgery_circuit(d,'Z',r_pre=d+1,r_merge=d+50,r_post=2*d)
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
    m=pymatching.Matching.from_detector_error_model(c.detector_error_model(decompose_errors=True,approximate_disjoint_errors=True),enable_correlations=True)
    n=r=0; tab=[];p=.16*np.exp(-(np.arange(d+50)+2)/30)
    for l in lines:
        op,*q=l.split()
        if op=='MR':
            if names[r]=='zz':
                if r==d+1: ix=np.array(cc.parity_records)-n
                assert len(ix)==d+1 and min(ix)>=0 and max(ix)<len(q)
                tab.append('X_ERROR(%s) '%p[r-d-1]+' '.join(q[i] for i in ix))
            r+=1
        if op in ('M','MR','MX'):n+=len(q)
        tab.append(l)
    assert r==len(names)
    D,O=stim.Circuit('\n'.join(tab)).compile_detector_sampler(seed=72400+d).sample(shots=2048,separate_observables=True)
    k=int((m.decode_batch(D,enable_correlations=True)^O)[:,0].sum())
    a=np.array([1.])
    for x in p[:d]:a=np.r_[a*(1-x),a*x]
    e=np.minimum(a,a[::-1]).sum()/2
    print(d,k,beta.ppf(1-.05/3,k+1,2048-k),(1-(1-2*e)**(d+1))/2,flush=True)
