from circuits import *
import stim
for arm in 'BC':
 d=9
 names=cn.phases(d,d+1,d+50*(arm=='B'),50*(arm=='C'),d,d)
 c=cn.noisy_cnot(d,'Z',names,.001)
 c.to_file(arm+'.stim')
 print(arm,c.num_detectors,flush=True)
