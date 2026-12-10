# P4 flagship-strengthening studies — results (2026-12-09)

All four studies ran under the amendment-v2 freezes. Every results file carries its freeze hash, and the freeze
and driver files match `P4_SHA256SUMS.txt`. Labels come from each freeze's own decision rule. Each claim is a
separate endpoint; nothing here is pooled across studies.

| Study | Frozen prediction | Outcome | Prediction |
|---|---|---|---|
| QC d9 | CHEAP | **NOT_CHEAP** (narrow) | failed |
| QC d15 | CHEAP | CHEAP (0 vs 0 failures in 1M shots) | met |
| TI9 always-hold (R2 replication) | ratio < 1 | **UNRESOLVED** 0.59 [0.36, 1.04] | not established |
| TI9 H_T trigger | BENEFIT, ≥ half retained | BENEFIT 0.89 [0.83, 0.99]; retained 27% [2%, 64%] | BENEFIT met; "≥ half" not met |
| TI9 H_I blind-hold vs informed-normal | ratio < 1 | **UNRESOLVED** 0.88 [0.50, 1.69] | not established |
| AMP s = 1 (R2 replication) | BENEFIT | **UNRESOLVED** 0.84 [0.56, 1.32] | not established |
| AMP trend | slope < 0 | BENEFIT_GROWS_WITH_AMPLITUDE, slope −0.86 [−1.19, −0.48] | met |
| AMP crossover | between s = 0.33 and 0.7 | s = 0.85 [0.61, 0.99] (found in 75% of replicates) | not met |
| MB d9 / 11 / 13 / 15 | — | BENEFIT at every distance | — |
| MB trend | GROWS | GROWS, slope −0.73 [−0.89, −0.42] per unit d | met |

## QC — quiet cost of the hold (p = 1e-3, D0C)
- **d9:** 247 normal vs 512 hold failures in 4M shots per action. The excess is 6.6e-5 [5.4e-5, 7.9e-5]. The
  CHEAP threshold is benefit/100 = 7.75e-5; the upper bound of the excess sits just above it, so the label is
  NOT_CHEAP. Break-even is 117 false alarms per burst (lower bound 98). The excess is mostly in the X basis
  (X 128 → 327, Z 119 → 185).
- **d15:** 0 vs 0 failures in 1M shots per action. The bootstrap interval is degenerate when there are zero
  failures. The conservative Clopper–Pearson bound on the hold rate (3.69e-6) is still just below benefit/100
  (3.90e-6), so CHEAP holds even without the bootstrap.

## TI9 — blind trigger and informed-decoder comparison (d9 CNOT, 64 events, 5k shots)
- The calibrated threshold is 38 in both bases. Quiet false triggers are 0.87% (Z) and 0.84% (X) per gate. The
  trigger fired on only 6.1% of burst shots.
- **Always-hold vs normal:** 0.59, UNRESOLVED. This is the R2 replication on a fresh bank, and it did not resolve.
- **Triggered vs normal:** 0.89, BENEFIT. But the trigger keeps only 27% [2%, 64%] of the always-hold benefit.
- **H_I:** 0.88 [0.50, 1.69], UNRESOLVED. The informed decoder alone gives 0.67 [0.56, 0.77] relative to the
  blind decoder on the normal schedule.
- **Basis asymmetry:** holding cuts Z failures from 1751 to 508, but X failures only from 1769 to 1558.

## AMP — amplitude dependence (d9 CNOT, 64 events, scales 0.33 to 1)
- Ratios by scale: 2.13 (HARM), 1.82 (HARM), 1.25 (UNRESOLVED), 0.84 (UNRESOLVED). The benefit grows with
  amplitude, but holding roughly doubles failures for weak bursts (s ≤ 0.5). The crossover is near s ≈ 0.85,
  higher than predicted.

## MB — distance trend with impacts matched in peak dose
| d | hold / normal [95%] | failures (hold / normal) | normal failure rate |
|---|---|---|---|
| 9 | 0.354 [0.224, 0.720] | 1830 / 5169 | 8.1e-3 |
| 11 | 0.184 [0.093, 0.778] | 295 / 1604 | 2.5e-3 |
| 13 | 0.046 [0.013, 0.813] | 116 / 2536 | 2.0e-3 |
| 15 | 0.0043 [0.0024, 0.026] | 27 / 6283 | 2.5e-3 |

- The distance trend survives dose matching. Normal-schedule severity is roughly flat from d11 to d15, but d9
  is still about 3–4× higher.
- `p4_mb_trend.json` has no `freeze_sha256` field of its own, because the driver does not write one. It is
  computed from the four per-distance files, and each of those carries the MB freeze hash.

## Reading across studies (not frozen inference)
- Both fresh-bank replications of the R2 d9 CNOT cell came out UNRESOLVED: TI9 always-hold 0.59 and AMP s = 1
  0.84. MB d9 resolves (0.35), but it uses the DSC schedule, dose-matched impacts and onset d−1, so it is not
  the same cell. The d9 CNOT always-hold benefit should not be described as established on these banks.
- The d9 weaknesses (QC narrowly NOT_CHEAP, trigger 27% retained, HARM for weak bursts) all point the same way.
  At d9 the hold pays only for strong bursts that are caught well. At d15 the quiet cost is unmeasurably small
  and the benefit is large.
