from bank14 import *
import hashlib
T=Path(os.environ['T'])
a=json.load(open(T/'M2A_W4_NATIVE_TRACE_METHODOLOGY_FREEZE.json'))
for name,entry in a['dependencies'].items():
 paths=list(Path(os.environ['P']).rglob({'pacer_p1_config.json':'config.json','pacer_p1_calibration_receipt.json':'PACER_BRIDGE_V1_CALIBRATION.json'}.get(name,name)))
 print(name,any(hashlib.sha256(p.read_bytes()).hexdigest()==entry['sha256'] for p in paths))
for file in ['pilot.log','B.log','C.log','quiet.log']:
 a=np.loadtxt(file,usecols=(1,3)) if file=='quiet.log' else [s.split() for s in open(file)]
 print(file,len(a))
