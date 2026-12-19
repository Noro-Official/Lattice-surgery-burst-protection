# T7 prelaunch audit

Date: 2026-12-14 (Asia/Shanghai)

## Freeze and parent data

- T7 is frozen as a post-M1, post-T6 mechanism follow-up. The original M1 outcomes were already available when T7 was designed; T7 is not a prospective confirmation of M1.
- Freeze: `T7_INFORMATION_ABLATION_FREEZE.json` (SHA-256 `e8cafc4b10ab408297bfdcc29d6c5bb7835ef334b62590297a528c099ecf253a`).
- Driver: `t7_information_ablation.py` (SHA-256 `e201d61b763780681e04dc5bceaa37f0550c4c6e7946f5da90538682bf94945d`).
- Actions workflow: `.github/workflows/pacer-t7-information-ablation.yml` (SHA-256 `74b55a1c89c6abc189456bcadb85cdb5eb56dc45cc59bb160fdf6cc700e452ca`).
- Three bundled event banks reproduce the M1 selected-bank hashes at d=9, 13, and 15. They contain 256 selected events per distance and are hash-bound in the freeze.
- The two readout tables are copied into both paths used by the M1 sampler and its pinned dependency check. Their SHA-256 values match the hashes in `S20_FOLLOWUP_FREEZE.json`, so the campaign will not use Monte Carlo regenerated lookup data.

## Pre-outcome checks

- The M1 source/freeze/selection contract verifies in the pinned Python environment.
- Late seam and matched-control detector selections contain 500, 700, and 800 IDs at d=9, 13, and 15. The control uses the same number of target-interior Z checks over the same final 50 ZZ rounds.
- At d=9, the full, seam-cut, and matched-control correlated decoders build with 20,820, 20,320, and 20,320 detectors, respectively. Sixteen separate-seed B/Z smoke shots pass through all three decoders.
- At d=13, the corresponding decoders build with 50,764, 50,064, and 50,064 detectors.
- At d=15, the corresponding decoders build with 72,480, 71,680, and 71,680 detectors.
- No main T7 outcome trajectories have been sampled. The 16 d=9 smoke shots use a frozen separate seed and are excluded from all analysis.

## Run plan

GitHub Actions will run 12 independent jobs in parallel: three distances × two physical schedules (B hold and C separate wait) × two bases. Each task has 256 selected events × 10,000 shots × burst/quiet conditions. The B hold samples each physical trajectory once and decodes it with the full, seam-cut, and matched-control models. Burst full-decoder counts must exactly reproduce the archived M1 event records.

The main run totals 61.44 million physical trajectories. The public hash entry must be present on `prereg-hashes` before the trigger marker is pushed.
