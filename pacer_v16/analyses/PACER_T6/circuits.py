import numpy as np, json,hashlib,os,sys
from pathlib import Path
from src.analysis import pacer_cnot_surgery as cn
M=Path(os.environ['M'])
freeze=json.loads((M/'M1_EQUAL_DURATION_FREEZE.json').read_text())
assert hashlib.sha256(Path(cn.__file__).read_bytes()).hexdigest()==freeze['source_hashes']['waveguide_cnot_surgery']
def check(d,arm,basis):
    names=cn.phases(d,d+1,d+50*(arm=='B'),50*(arm=='C'),d,d+50*(arm=='D'))
    cc=cn.cnot_circuit(d,basis,names)
    c=cc.circuit
    rounds=[]; n=0
    for op in c:
        if op.name=='MR': rounds.append((n,op.num_measurements))
        n+=op.num_measurements
    assert len(rounds)==len(names)
    paths=[]; lengths=[]
    for key,phase in [('a','zz'),('b','xx')]:
        rr=[rounds[i] for i,v in enumerate(names) if v==phase]
        assert len(set(t[1] for t in rr))==1
        for j in cc.records[key]:
            assert 0<=j-rr[0][0]<rr[0][1]
            paths.append([u+j-rr[0][0] for u,_ in rr])
        lengths.append(len(rr))
    assert len(paths)==2*(d+1)
    cols=np.concatenate(paths); assert len(np.unique(cols))==len(cols)
    conv=c.compile_m2d_converter(skip_reference_sample=True)
    def syndrome(rows):
        m=np.zeros((len(rows),n),dtype=bool)
        for i,row in enumerate(rows):m[i,row]=1
        return conv.convert(measurements=m,separate_observables=True)
    det,obs=syndrome(paths)
    assert not det.any()
    assert not obs[:,0].any()
    assert np.array_equal(obs[:,1],np.repeat([basis=='Z',basis=='X'],d+1))
    # Extract H,L on every column of each record path. Verify incidence of a line.
    h=[];l=[]
    for p in paths:
        a,b=syndrome([[j] for j in p])
        i,j=np.where(a)
        assert len(i)==2*(len(p)-1) and np.all(np.diff(i[np.argsort(j,kind='stable')].reshape(-1,2),axis=1)==1)
        assert np.array_equal(np.bincount(i),[1]+[2]*(len(p)-2)+[1])
        h.extend([np.flatnonzero(x).tolist() for x in a]);l.extend((b[:,0]*1+b[:,1]*2).tolist())
    assert len(set(sum(h,[])))==len(cols)-len(paths)
    probes={}
    for k in ('a','b','c','s1','s2'):
        a,b=syndrome([[cc.records[k][0]]]);probes[k]=[int(a.sum()),int(b[0,0])+2*int(b[0,1])]
    path=Path(f'd{d}{arm}{basis}.json')
    path.write_text(json.dumps(dict(d=d,arm=arm,basis=basis,paths=paths,H_columns=h,L_masks=l,probes=probes,rounds=lengths)))
    print(path,lengths,probes,flush=True)
if __name__=='__main__':
 for d in [9,15,17,11,13]:
    for arm in 'CBAD':
        for basis in 'ZX':
            if not Path(f'd{d}{arm}{basis}.json').exists():check(d,arm,basis)
