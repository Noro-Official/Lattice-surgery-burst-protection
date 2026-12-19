from circuits import *
import types
class Recorder:
    def __init__(self):
        self.n=self.nd=0; self.rounds=[];self.h={};self.l={}
    def append(self,op,t=(),a=None):
        if op in ('M','MX','MR'):
            if op=='MR':self.rounds.append((self.n,list(t)))
            self.n+=len(t)
        elif op=='DETECTOR':
            for j in t:self.h.setdefault(self.n+j,[]).append(self.nd)
            self.nd+=1
        elif op=='OBSERVABLE_INCLUDE':
            for j in t:self.l[self.n+j]=self.l.get(self.n+j,0)^(1<<a)
def run(d,arm,basis):
    names=cn.phases(d,d+1,d+50*(arm=='B'),50*(arm=='C'),d,d+50*(arm=='D'))
    cc=cn.cnot_circuit(d,basis,names); c=cc.circuit
    paths=[];lengths=[];used=set()
    assert len(names)==len(c.rounds)
    for tag,ph in [('a','zz'),('b','xx')]:
        rr=[u for u,v in zip(c.rounds,names) if v==ph]; lengths.append(len(rr))
        for j in cc.records[tag]:
            q=rr[0][1][j-rr[0][0]]
            p=[n+targets.index(q) for n,targets in rr]
            assert p[0]==j
            h=[set(c.h.get(i,[])) for i in p]
            edges=set().union(*h)
            assert len(edges)==len(p)-1 and not edges&used
            assert sum(map(len,h))==2*len(edges) and all(len(u&v)==1 for u,v in zip(h,h[1:]))
            assert [c.l.get(i,0) for i in p]==[2*int((basis=='Z')==(tag=='a'))]+[0]*(len(p)-1)
            used.update(edges);paths.append(p)
    assert len(paths)==2*(d+1)
    cols=sum(paths,[])
    probes={k:[len(c.h.get(v[0],[])),c.l.get(v[0],0)] for k,v in cc.records.items() if k!='frame'}
    res=dict(d=d,arm=arm,basis=basis,paths=paths,H_columns=[c.h.get(i,[]) for i in cols],L_masks=[c.l.get(i,0) for i in cols],probes=probes,rounds=lengths)
    path=Path(f'd{d}{arm}{basis}.json')
    if path.exists():assert json.loads(path.read_text())==res
    path.write_text(json.dumps(res))
    print(path,len(used),flush=True)
if __name__=='__main__':
    cn.stim=types.SimpleNamespace(Circuit=Recorder,target_rec=lambda x:x)
    for d in [9,11,13,15,17]:
        for arm in 'ABCD':
            for b in 'ZX':run(d,arm,b)
