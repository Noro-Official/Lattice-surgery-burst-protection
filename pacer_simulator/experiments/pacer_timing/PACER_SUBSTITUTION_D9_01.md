# PACER substitution pilot, distance 9

This is the matched protection-by-schedule pilot proposed for PACER. It uses the existing 37-round, keep-T distance-nine CNOT, P1's typed check-site protection response, and the P4 burst convention with a 30-round relaxation envelope and a 0.02 slow dephasing term.

The pre-outcome matrix is:

| Protected sites | Extra ZZ rounds |
|---:|---:|
| 0, 40, 80, 120 | 0, 25, 50 |

Each cell uses the same 64 frozen physical impacts, 1,000 shots per impact, and both logical bases. That is 1,536,000 burst circuit shots. Quiet calibration adds 6,000 shots. Each sampled record is replayed through D0, D0C, F, and FC. F and FC receive the true burst model and are oracle references; they are excluded from deployable optimizer inputs. The current estimated-burst decoder and sensor-trigger policies are not in this pilot.

Protection budgets are exact prefixes of a fixed typed-depth ordering. X and Z checks are advanced in proportion to their eligible counts, which makes every budget nested. The ordering is frozen into the event-bank artifact before the outcomes run. Seam-only sites keep the PACER model's fixed strong-gap behavior and are excluded from the stated protection budget.

The q-phi term follows the current PACER implementation and remains independent of the gap mask. Results therefore measure the protection response already encoded in P1 while retaining the existing separate dephasing contribution.

## Run

Run from the pacer_simulator directory after installing its pinned dependencies:

    python experiments/pacer_timing/pacer_substitution_d9.py protocol
    python experiments/pacer_timing/pacer_substitution_d9.py freeze-bank
    python experiments/pacer_timing/pacer_substitution_d9.py run
    python experiments/pacer_timing/pacer_substitution_d9.py analyze

The event bank and result checkpoint refuse overwrite. The run command resumes a matching checkpoint after interruption and rejects a checkpoint if its protocol, bank, runner, or upstream source hashes differ. Keep the generated bank and result files with the analysis so the impact-level pairing remains inspectable.

The analysis reports conditional quiet and burst risks, simultaneous upper bounds, and the matched additive protection-schedule interaction for each basis and decoder. It does not compute operational failure probability because the burst incidence and target failure rate are not part of this pilot protocol. Supply those values when converting the optimizer input rows through Breakwater's joint reliability search.

This is an exploratory pilot, not rare-failure confirmation. Policy selection based on these outcomes should be followed by a separate, untouched confirmation bank.
