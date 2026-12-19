"""Fresh paired test on archived d=9 circuit. Run from replay/."""
import numpy as np,stim,pymatching
from controls import Projection
print(stim.__version__,pymatching.__version__,np.__version__,flush=True)
c=stim.Circuit.from_file('9.stim')
conv=c.compile_m2d_converter(skip_reference_sample=True)
ms=[]
for i in [-1,1,4]:
 f=Projection(9,i) if i>=0 else None
 z=f.project(c) if f else c
 dem=z.detector_error_model(decompose_errors=True,approximate_disjoint_errors=True)
 print('view',i,z.num_detectors,len(dem.shortest_graphlike_error()) if i==1 else 9,flush=True)
 ms.append((f,pymatching.Matching.from_detector_error_model(dem,enable_correlations=True)))
seam=np.array([152,154,156,158,160,165,167,169,171,173])
def columns(indices,n):
 return 2400+250*np.arange(n)[:,None]+indices
x=np.zeros((10,c.num_measurements),bool)
x[np.arange(10),columns(seam,59)]=True
d,o=conv.convert(measurements=x,separate_observables=True)
assert not d.any() and o[:,1].all()
rng=np.random.default_rng(691225)
sm=c.compile_detector_sampler(seed=691226)
for name,idx,rate,N in [('quiet',seam,0,32),('seam',seam,.20,16),('control',np.arange(10),.20,16)]:
 hist=np.zeros(8,int)
 for k in range(N):
  D,O=sm.sample(512,separate_observables=True)
  if rate:
   x=np.zeros((512,c.num_measurements),bool)
   x[:,columns(idx,9)]=rng.random((512,9,10))<rate
   d,o=conv.convert(measurements=x,separate_observables=True)
   D^=d;O^=o
  code=sum((1<<i)*(mat.decode_batch(f.transform(D) if f else D,enable_correlations=True)^O)[:,1].astype(int) for i,(f,mat) in enumerate(ms))
  hist+=np.bincount(code,minlength=8)
 print(name,hist.tolist(),flush=True)
