exec(open('bridge.py').read().split("test('bridge'")[0])
import numpy as np,pymatching
orig=stim.Circuit.from_file('B.stim')
keep=np.array([i not in rep for i in range(len(coords))])
dec=[]
for label,txt in [('cut',str(orig)),('bridge',s)]:
    it=iter(keep)
    c=stim.Circuit('\n'.join(l for l in txt.splitlines() if not l.startswith('DETECTOR') or next(it)))
    assert c.num_detectors==20320
    dem=c.detector_error_model(decompose_errors=True,approximate_disjoint_errors=True)
    dec.append(pymatching.Matching.from_detector_error_model(dem,enable_correlations=True))
    print(label,'ready',flush=True)
sample=orig.compile_detector_sampler(seed=15122697)
rr=[]
for j in range(16):
    d,o=sample.sample(128,separate_observables=True)
    vals=[]
    for i,mat in enumerate(dec):
        if i:
            for x,y in rep.items():d[:,y]^=d[:,x]
        vals.append(mat.decode_batch(np.ascontiguousarray(d[:,keep]),enable_correlations=True)^o)
    rr.append(np.array(vals))
    print(j,np.concatenate(rr,axis=1).sum(1),flush=True)
v=np.concatenate(rr,axis=1)
np.save('quiet.npy',v)
a,b=v[:,:,1];print('discordant',sum(a&~b),sum(b&~a))
