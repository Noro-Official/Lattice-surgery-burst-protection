import m2a_waveforms as w,numpy as np,os
from pathlib import Path
m=w.m1
def bank(d):
 return np.load(Path(os.environ['T'])/f't7_inputs/t7_m1_selected_impacts_d{d}.npz')['xs']
def model(d):return dict(d=d,layout=m.cn.cnot_layout(d),R=4*d+51)
if __name__=='__main__':
 P=model(9);print(P['layout'].__dict__.keys());print([x.max() for x in w.waveform_channels(P,bank(9)[0],8,'W1_native')])
