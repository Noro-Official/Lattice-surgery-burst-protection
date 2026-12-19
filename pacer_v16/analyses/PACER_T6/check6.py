import json,stim,numpy as np
for arm in 'BC':
    c=stim.Circuit.from_file(arm+'.stim')
    assert c==stim.Circuit.from_file('fast'+arm+'.stim')
    d=json.load(open('d9'+arm+'Z.json'))
    paths=d['paths'][:10]; n=len(paths[0])
    conv=c.compile_m2d_converter(skip_reference_sample=True)
    rng=np.random.default_rng(9000)
    m=np.zeros((32,c.num_measurements),bool)
    m[:,paths]=rng.integers(2,size=(32,10,n))
    det,obs=conv.convert(measurements=m,separate_observables=True)
    z=np.zeros_like(det)
    for i,col in enumerate(d['H_columns'][:10*n]):
        for h in col:z[:,h]^=m[:,paths[i//n][i%n]]
    assert np.array_equal(z,det) and not obs[:,0].any() and np.array_equal(obs[:,1],m[:,np.array(paths)[:,0]].sum(1)%2)
    print(arm,'passed',flush=True)
