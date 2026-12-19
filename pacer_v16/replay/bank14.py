from test import *
import json
def fresh(d):
 b=w.load_event_bank_artifact(json.load(open(Path(os.environ['T'])/'results/m2a_waveforms_preflight.json')),d)
 assert np.array_equal(b['site_ids'],model(d)['layout'].site_ids)
 return b['x0']
