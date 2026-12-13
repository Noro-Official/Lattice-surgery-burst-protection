# PACER substitution pilot, d=9: results

## Run record

The frozen pilot completed on 2026-12-13. It contains 64 matched radiation
impacts, 1,536,000 burst circuit shots, and 6,000 quiet shots. The analysis has
96 decoder/basis cells and 48 paired protection-by-schedule interaction
estimates. The event bank, result checkpoint, and machine-readable analysis are
in `results/pacer_substitution_d9_01/`.

- Study: `PACER_SUBSTITUTION_D9_01`
- Protocol SHA-256: `f6d5e549b7f4592c2b8ef6ce53f5776782465a01fbb2db259449ff39dba1dbbb`
- Event-bank SHA-256: `9a7372347a06484c86423d1a290b48bf0d97029eb83b856ede49f7e676215ba1`
- Experiment SHA-256: `0211c3d128d29276ca115afdc76e6b7eb8a329092b75e175cc147d4e5b759260`

The 95% risk bounds use a three-family union bound over impact-cluster
bootstrap bounds, per-impact shot bounds, and quiet-shot bounds. Interaction
intervals are a separate simultaneous 95% family across all 48 comparisons.

## Conditional burst risks

The table gives point estimates at zero protection, with the simultaneous
upper bound in parentheses. Rates are per CNOT conditional on one impact.

| Decoder | Extra ZZ rounds | X basis | Z basis |
| --- | ---: | ---: | ---: |
| D0 | 0 | 2.469e-3 (1.822e-2) | 0.438e-3 (1.390e-2) |
| D0 | 25 | 4.828e-3 (2.293e-2) | 0.391e-3 (1.379e-2) |
| D0 | 50 | 6.766e-3 (2.648e-2) | 0.484e-3 (1.406e-2) |
| D0C | 0 | 0.969e-3 (1.512e-2) | 0.125e-3 (1.308e-2) |
| D0C | 25 | 2.094e-3 (1.765e-2) | 0.125e-3 (1.308e-2) |
| D0C | 50 | 2.844e-3 (1.927e-2) | 0.094e-3 (1.300e-2) |

At the standard schedule, protecting 120 sites changed D0's point estimates
from 2.469e-3 to 2.047e-3 in X and from 0.438e-3 to 0.328e-3 in Z. D0C changed
from 0.969e-3 to 0.953e-3 in X and from 0.125e-3 to 0.109e-3 in Z. With a
50-round hold, those protection changes were smaller for D0; D0C's X-basis
estimate rose from 2.844e-3 to 3.031e-3.

All 48 protection-by-schedule interaction intervals include zero. The pilot
therefore does not resolve a protection/scheduling interaction. The intervals
are wide, so this is not evidence that the interaction is absent.

At zero protection, adding fixed holds raised the X-basis point estimates for
both deployable decoders: D0 went from 2.469e-3 to 4.828e-3 and 6.766e-3 at 25
and 50 rounds; D0C went from 0.969e-3 to 2.094e-3 and 2.844e-3. The holds add
67.6% and 135.1% to the 37-round operation. These estimates do not show a
benefit from the fixed holds in this pilot model.

## Limits and next input

The quiet point estimates are zero or one failure per 1,000 shots; their
simultaneous upper bounds are 7.25e-3 or 9.60e-3. Burst upper bounds are
  1.30e-2 to 2.67e-2, substantially above the point estimates. This 64-impact
pilot is exploratory and does not certify rare-failure reliability.

The pilot evaluates deployable D0 and D0C plus oracle references F and FC. It
does not include an estimated-burst decoder or sensing triggers. The existing
q-phi contribution remains independent of the protection mask. No operational
failure probability or best policy can be selected until a burst probability
and target failure rate are declared. The Breakwater adapter is documented in
`docs/JOINT.md` and implemented in `breakwater_qec.pacer_pilot`.

Use a separate, untouched confirmation impact bank before using a selected
policy as a reliability demonstration.
