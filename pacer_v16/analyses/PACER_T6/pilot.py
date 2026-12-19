import stim,numpy as np,pymatching,json,re,os,time
from pathlib import Path
def run(arm):
    while not Path(arm+'.stim').exists():time.sleep(2)
    c=stim.Circuit.from_file(arm+'.stim')
    nr=59 if arm=='B' else 9
    data=json.load(open('d9'+arm+'Z.json'))
    col=data['H_columns']
    ix=np.array([[next(iter(set(col[k*nr+j])&set(col[k*nr+j+1]))) for j in range(nr-1)] for k in range(10)])
    assert len(np.unique(ix))==ix.size
    ablate=set(ix[:,8:].ravel())
    dets=[tuple(map(int,m.split(', '))) for m in re.findall(r'DETECTOR\(([^)]+)\)',str(c))]
    assert len(dets)==c.num_detectors
    print(arm,ix.shape,dets[ix[0,0]],flush=True)
    groups={'full':set()}
    if arm=='B':
        control=set()
        for t in sorted(set(dets[i][2] for i in ablate)):
            candidates=[i for i,(x,y,z) in enumerate(dets) if z==t and x>20 and x<38 and (x+y)%4==0 and 0<y<18]
            control.update(candidates[:10])
        assert not (control&ablate) and len(control)==len(ablate)==500
        groups.update(cut=ablate,control=control)
    dec={}
    for label,drop in groups.items():
        keep=np.array([i not in drop for i in range(len(dets))])
        it=iter(keep)
        mod=stim.Circuit('\n'.join(line for line in str(c).splitlines() if not line.startswith('DETECTOR') or next(it)))
        dem=mod.detector_error_model(decompose_errors=True,approximate_disjoint_errors=True)
        dec[label]=(keep,pymatching.Matching.from_detector_error_model(dem,enable_correlations=True))
    rng=np.random.default_rng(14122026)
    sampler=c.compile_detector_sampler(seed=22501+ord(arm))
    out=[]
    for k in range(32):
        det,obs=sampler.sample(128,separate_observables=True)
        noise=rng.random((128,10,59))[:,:,:nr]
        rows=[]
        for q in [0,.16]:
            f=noise<q*np.exp(-(np.arange(nr)+2)/30)
            y=det.copy();y[:,ix]^=f[:,:,1:]^f[:,:,:-1]
            l=obs.copy();l[:,1]^=np.logical_xor.reduce(f[:,:,0],axis=1)
            rows.append([mat.decode_batch(np.ascontiguousarray(y[:,keep]),enable_correlations=True)^l for keep,mat in dec.values()])
        out.append(np.array(rows,dtype=bool))
        if k in (0,3,7,15,31):
            v=np.concatenate(out,axis=2)
            np.save('pilot'+arm+'.npy',v)
            print(arm,k+1,v.sum(axis=2).tolist(),flush=True)
for arm in 'BC':run(arm)
