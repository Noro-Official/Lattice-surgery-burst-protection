"""Re-run one impact of a pre-registered MB study and compare with the published counts.

Usage:  python reproduce_impact.py DISTANCE INDEX
Example: python reproduce_impact.py 9 63     (the heaviest d=9 impact)

Requires results/p4_mb_selection.json and results/p4_mb_d<D>.json from the paper's
data repository in experiments/pacer_timing/results/.
"""
import json
import sys
import time

import numpy as np

import pinned_env

D, I = int(sys.argv[1]), int(sys.argv[2])
print("pinned files match the freeze:", pinned_env.activate("P4_MB_FREEZE.json"))
import p4_flagship_studies as m  # noqa: E402

freeze, context = m.load("mb")
sel = json.loads((m.RES / "p4_mb_selection.json").read_text())
base = m.configure(context, D)
xs, _labels, meta = m.bank(freeze, base, freeze["selection"]["pools"][str(D)])
print("impact pool hash matches the selection:", meta["sha256"] == sel["per_distance"][str(D)]["pool_sha256"])
idx = np.asarray(sel["per_distance"][str(D)]["chosen_indices"], int)
xs = xs[idx]
print("median log10 peak dose:", float(np.median(np.log10(xs.max(axis=1)))), "selection:", sel["per_distance"][str(D)]["median_log10_peak_dose"])
t = time.time()
models = m.upstream.prepare_models(base)
print(f"circuits built in {time.time() - t:.0f} s")
b = freeze["burst_model"]
tau, q_phi = int(b["tau_rounds"]), float(b["q_phi"])
shots = int(freeze["logical_sampling"]["shots_per_event_basis_action"][str(D)])
row = {"event_index": int(idx[I])}
for basis in ("Z", "X"):
    seed = m.p.task_seed(int(freeze["logical_sampling"]["trajectory_seed_base"]), freeze["study_id"], D, I, basis)
    for action in ("base", "hold50"):
        mm = models[(basis, action)]
        ch = m.r2.plateau_event_channels(mm, xs[I], D - 1, tau, q_phi)
        row[f"{basis}_{action}"] = int(m.run_shots(mm, ch, shots, seed, ("D0C",), None)["D0C"].sum())
pub = json.loads((m.RES / f"p4_mb_d{D}.json").read_text())["event_records"][I]
print(json.dumps({"rerun": row, "published": pub}, indent=1))
