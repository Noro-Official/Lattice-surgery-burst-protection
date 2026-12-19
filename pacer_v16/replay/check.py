import sys
s=open(sys.argv[1]+'.py').read().split('    m=pymatching')[0]
s=s.replace('d+50,0,d,d','d,50,d,d').replace('r_merge=d+50,r_post=2*d','r_merge=d,r_post=2*d+50')
exec(s+"""
    rr=[];n=0
    for op in c:
        if op.name=='MR':rr.append((n,op.num_measurements))
        n+=op.num_measurements
    start=rr[d+1][0]
    cols=np.array(cc.parity_records if hasattr(cc,'parity_records') else cc.records['a'])-start
    idx=np.array([r+cols for r,k in rr[d+1:2*d+1]]).T
    conv=c.compile_m2d_converter(skip_reference_sample=True)
    x=np.zeros((d+1,n),bool)
    for j,row in enumerate(idx):x[j,row]=1
    D,O=conv.convert(measurements=x,separate_observables=True)
    assert not D.any() and O[:,0 if hasattr(cc,'parity_records') else 1].all()
    print(d,idx.shape,'ok')
""")
