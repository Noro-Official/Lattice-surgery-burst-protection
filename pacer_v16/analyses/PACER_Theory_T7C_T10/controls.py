"""T7D projection adapter. Use one instance per detector layout. Zero-based variant IDs match maps.py."""
import numpy as np,stim
from pathlib import Path
class Projection:
    def __init__(self,d,variant):
        n,m=map(int,Path(f'{d}.map').read_text().splitlines()[0].split())
        assert 0<=variant<m
        self.rep=np.fromstring(Path(f'{d}.map').read_text().splitlines()[variant+1],sep=' ',dtype=int)
        self.keep=self.rep==np.arange(n)
        self.fold=np.flatnonzero(~self.keep&(self.rep>=0))
        assert self.keep[self.rep[self.fold]].all()
        self.reference=stim.Circuit.from_file(f'{d}.stim')
    def transform(self,det):
        assert det.dtype==np.bool_ and det.ndim==2 and det.shape[1]==len(self.rep)
        a=det.copy()
        for i in self.fold:a[:,self.rep[i]]^=a[:,i]
        return np.ascontiguousarray(a[:,self.keep])
    def project(self,circuit):
        # Only project the known background circuit. Sample physical trajectories on the original.
        if circuit!=self.reference:raise ValueError('Detector layout must be independently aligned to the archived circuit')
        lines=str(circuit).splitlines();n=0;inds=[];offsets=[]
        for i,line in enumerate(lines):
            op=line.split('(')[0].split()[0]
            if op in ('M','MR','MX'):n+=len(line.split())-1
            if op=='DETECTOR':inds.append(i);offsets.append(n)
        assert n==circuit.num_measurements and len(inds)==len(self.keep)
        import re
        def row(i):return {offsets[i]+int(j) for j in re.findall(r'rec\[(-?\d+)\]',lines[inds[i]])}
        for i in self.fold:
            j=self.rep[i]; assert i<j
            v=row(i)^row(j)
            lines[inds[j]]=lines[inds[j]].split(' rec')[0]+''.join(f' rec[{x-offsets[j]}]' for x in sorted(v))
        for i in np.flatnonzero(~self.keep):lines[inds[i]]=''
        out=stim.Circuit('\n'.join(lines));assert out.num_detectors==sum(self.keep)
        return out
if __name__=='__main__':
    rng=np.random.default_rng(151225)
    for d in [9,13,15]:
        c=stim.Circuit.from_file(f'{d}.stim')
        m=rng.integers(2,size=(32,c.num_measurements),dtype=np.uint8).astype(bool)
        def read(c):return c.compile_m2d_converter(skip_reference_sample=True).convert(measurements=m,separate_observables=True)
        D,O=read(c)
        for v in [3,4]:
            f=Projection(d,v);a,b=read(f.project(c))
            assert np.array_equal(a,f.transform(D)) and np.array_equal(b,O)
            print(d,v,D.shape,a.shape,'ok',flush=True)
