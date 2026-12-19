from test import *
for d in [9,13,15]:
 P=model(d); L=P['layout'];ix=[i for i,q in enumerate(L.ancilla_ids) if L.region[q]=='seam_zz']
 assert len(ix)==d+1
 out=[]
 for i,x in enumerate(bank(d)):
    a,b=[u[d+1:2*d+1,ix] for u in w.waveform_channels(P,x,d-1,'W1_native')[-2:]]
    assert np.max(a+b)<1
    q=.005*(1-a-b)+np.minimum(a,b)
    v=np.ones((1,d+1))
    for r in q:v=np.concatenate([v*r,v*(1-r)])
    out.append((1-np.prod(1-np.minimum(v,v[::-1]).sum(0)))/2)
    if i%32==31:print(d,i,np.mean(out),flush=True)
 np.savetxt('floor%d.csv'%d,out)
