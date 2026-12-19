# A2 reversal prediction — written before reading amp2.out or C.out

Written 15 December 2026, about 22:35, before any amplitude-scan or split-arm (C) rows were read. The only amplitude row seen was the trivial q0 = 0.5, H = 0 point (failure 0.50).

## Setup
- Held arm B: ZZ merge for d + H rounds, with the readout channel q_t = q0·exp(−(t+2)/30) applied to the merged-check records.
- Split arm C: ZZ merge for d rounds under the same channel, then H separated rounds, at equal duration.
- Arm A (keep='A') circuit, as in V14's new.py: PyMatching decoder built without the readout channel.

## Prediction (structural, from Part I Thm 1 plus the seam dead time)
1. **Split arm.** C's failure is set by the readout risk at n = d: F_C(q0, H) ≈ R(q0; n = d) + b_C(H). Here R is the isolated-model parity risk, delayed by the seam dead time δ (in rounds), and b_C(H) is the background over the split arm's H separated rounds.
2. **Held arm.** F_B(q0, H) ≈ R(q0; n = d + H − δ) + b_B(H), where b_B(H) is the background over H extra merged rounds.
3. **When holding helps.** B beats C iff R(q0; d − δ) − R(q0; d + H − δ) > b_B(H) − b_C(H) ≡ Δb(H).
   - Δb(H) is a property of the quiet circuit: the merged-versus-separated idle cost. It is measured from the q0 = 0 baselines.
4. **Reversal amplitude.** Because R(q0; d) falls steeply as q0 falls (Table E1: the required n halves from q0 = 0.5 to 0.16), there is a reversal amplitude q0† below which holding loses: q0† solves R(q0†; d − δ) ≈ Δb(H) + R(q0†; d + H − δ) ≈ Δb(H).
5. **Numerical prediction.** Use δ = 5 rounds, from the partial A1 lag at d = 9, and the isolated R at d = 9.
   - R(q0; n = 4) = 0.5 · [1 − (1 − 2e)^10], where e is the track error for 4 rounds of the q0 profile.
   - q0† is the q0 at which this equals Δb(50), once Δb is measured.
   - The exact number will be filled in from the q0 = 0 baselines below **before** opening C.out or amp2.out.
6. **Qualitative predictions, fixed now:**
   - (a) At q0 = 0.5 and 0.3, holding B wins at every H ≥ 10.
   - (b) The B advantage F_C − F_B shrinks monotonically as q0 decreases.
   - (c) A reversal (F_B > F_C) appears at q0 ≤ 0.08 for H = 50 at d = 9, if Δb(50) ≳ 10⁻³. If Δb(50) < 10⁻⁴, no reversal appears within the scanned amplitudes.
   - (d) At d = 13 the reversal amplitude is lower than at d = 9, because R(q0; d) is smaller at larger d.

## Numerical fill-in (to be completed from baselines only)
(pending)

## Cloud session's B predictions (logged 15 Dec 22:30, before any A2 or C rows were read by either session)
q0† (isolated model, hold pays iff R(d)−R(d+H) > H·c), for H = 10/20/50:
- d=9:
  - c=1e-6: .030/.034/.041
  - c=1e-5: .048/.055/.066
  - c=1e-4: .077/.089/.108
  - c=1e-3: .125/.146/.180
- d=13:
  - c=1e-6: .062/.068/.078
  - c=1e-5: .087/.097/.111

Lag-shifted q0† at H=50, for c = 1e-6/1e-5/1e-4/1e-3:
- d=9:
  - Δ=0: .041/.066/.108/.180
  - Δ=5: .001/.005/.015/.048
  - Δ=6: .001/.005/.014/.047
- d=13:
  - Δ=0: .078/.111/.159/.233
  - Δ=5: .022/.040/.072/.134
  - Δ=6: .021/.038/.069/.128

Optimal fixed hold H*, d=9, for q0 = .5/.3/.16/.08/.04:
- c=1e-6: 43/29/16/8/4
- c=1e-5: 39/25/13/6/2
- c=1e-4: 35/21/10/2/0
- c=1e-3: 29/16/6/0/0

## Mac inputs available so far (from A1 and baselines only)
- No-T6 baseline, d=9, H=0: 3/50000 = 6e-5. The H=20 and H=50 baselines and the C-arm baselines are pending, so c is not yet measured.
- A1 lag Δ = d+H − n_eff, where R_iso(n_eff) = F_circ, at q0 = .16 and d = 9:
  - H=0: Δ = 2.6
  - H=5: Δ = 5.3
  - H=10: Δ = 7.0
- The lag grows with n. A pure delay would keep it constant; instead n_eff/n is 0.71, 0.62, 0.63. That looks like a rate reduction, κ ≈ 0.63 of the evidence per round, rather than a fixed dead time.
- Revised working model for the A2 prediction: F_circ(q0, n) ≈ R_iso(q0; κ·n) with κ = 0.63 (from A1 at H = 5 and 10).

## Mac numerical prediction (fixed here, before A2 and C are read)
q0† at H=50 under the κ-model. It will be computed by script a2_predict.py from κ = 0.63 and c from baselines. Recorded below once c is measured.

## Reproducibility note (from cloud session, 15 Dec ~22:45)
- Stim's seeded sampling is bit-exact only on the same CPU architecture.
- The ARM Mac reproduces V14 exactly: new.py gives 13/2/0, and hold 7/50 gives k=2.
- x86 gave 18/3/0 and k=3, with identical R_iso. That is statistically consistent but not bit-exact.
- Methods should state the architecture, and use statistical gates for cross-machine replication.
- PC gate (Windows x86, numpy 2.4.6, scipy 1.17.1):
  - new.py 10/3/0 at 2048 shots.
  - 50k-shot check: d=5 6.36e-3 vs V14 6.35e-3; d=7 8.2e-4 vs V14 9.8e-4.
  - R_iso identical. Passed as a statistical gate.

## Mac numerical prediction — FIXED 15 Dec ~22:45, before reading any A2 (amp) or q0>0 C rows
Inputs, taken only from baselines and A1/T2:
- Quiet-circuit per-round cost.
  - B arm, q0=0, d=9: 3, 1, 4 failures per 50k at H = 0, 20, 50.
  - C arm, q0=0: 3 and 2 at H = 10, 20.
  - Hence c = Δb/H ≤ ~1e-6 per round (consistent with 0).
- Blind-matcher lag Δ ≈ 5–7 rounds (from A1).
- Cloud lag-shifted table, c = 1e-6, H=50: q0† ≈ 0.001 (d=9) and 0.022 (d=13).

Predictions for the T6 amplitude scan (V14's blind matcher, equal duration, τ=30):
- P1. No reversal anywhere in the scanned range (q0 = 0.04–0.5) at d=9: F_B ≤ F_C within errors for every H ∈ {10, 20, 50}.
- P2. The hold advantage F_C − F_B falls monotonically with q0.
  - At q0 = 0.04 both arms are within a few background events of each other: F ≲ 2e-4 at d=9, so the difference is unresolvable.
- P3. At d=13 there is also no reversal down to q0 = 0.04. The predicted q0† ≈ 0.02 is below the scan.
- P4. Consequence for V14: under the T6 readout-only channel the hold never loses, because a quiet merged round is nearly free.
  - V14's observed reversal at weaker onset amplitude must come from the burst's exposure cost: physical errors in the extra merged rounds, which the T6 channel lacks. The prediction is then c_burst ≫ 1e-6.
  - The A4 burst arms at H = 10/20/30/50 should show the cost through F_B(H) rising with H at weak onset.

## Blinding note
- The PC sent one informed d=13 row (H=0: 861/50000 = 0.0172) before the Mac's d=11–15 exact-ML predictions were logged.
- Those predictions are computed mechanically from DEM rates (readout 0.0092, p_seam 0.0043), with no tunable inputs, so the exposure cannot bias them. It is disclosed here anyway.

## Logged 15 Dec ~22:55: exact-ML predictions for the sealed q0=.5 band-off+informed cells
Prediction for d=9, q0=0.5, τ=30, at background 0.009 with no seam faults (the band-off analogue). Hard-decision failure at H = 0/10/20/30:
- 0.500 / 0.395 / 0.070 / 0.0025

## Logged 16 Dec ~00:05: exact-ML predictions at DEM rates (hard-decision; before unsealing the PC's informed d≥11 and τ60/120 band-off rows)
Informed circuit, q0=0.16, τ=30, at p_seam 0.0043 and readout 0.0092–0.0093. Failure at H = 0/5/10/15:
- d=11: 0.0316 / 0.00405 / 4.5e-4 / 5e-5
- d=13: 0.0164 / 0.00195 / 1.5e-4 / <5e-5 (H=0 had been seen: 0.0172)
- d=15: 0.00775 / 8.0e-4 / 5e-5 / <5e-5

Band-off+informed, d=9, q0=0.5, τ=60 (no seam faults, background 0.009). Failure at H = 30/45/60:
- 0.185 / 0.0126 / 2.5e-4

Not blinded: informed d=9, q0=0.5, seam noisy. The PC rows were seen before these predictions were computed. The predictions are mechanical, using DEM rates only.
- τ=30, H = 0/10/20/30: ML 0.503 / 0.418 / 0.116 / 0.0091; circuit 0.504 / 0.420 / 0.119 / 0.0098
- τ=60, H = 30/45: ML 0.261 / 0.0394; circuit 0.264 / 0.0428

Already confirmed blind: band-off+informed, q0=0.5, τ=30.
- PC: 0.5037 / 0.4021 / 0.0735 / 0.0032
- Prediction: 0.500 / 0.395 / 0.070 / 0.0025

## Logged 16 Dec 08:23: τ=120 predictions (no PC τ120 rows seen by the Mac)
d=9, q0=0.5, τ=120, failure at H = 60/90/120:
- band-off+informed (no seam faults): 0.088 / 7e-4 / <5e-5
- informed with seam noise (p_seam 0.0043): 0.183 / 0.0088 / 5e-5

d=9, q0=0.5, τ=60, informed with seam noise, failure at H = 60/90:
- 0.00165 / <5e-5

Seam penalty in rounds (informed vs quiet seam at matched failure): about 4 at τ=30, ~7 at τ=60, ~15 at τ=120. That is roughly linear in τ, as the dead-time law predicts.

## Logged 16 Dec (see timestamp line below): R-test predictions, before any arm-A burst rows exist
Purpose: test where V14's weaker-amplitude reversal (hold worse than standard) comes from.
Design (to be run on the PC):
- The 256 selected M1 impacts (T7 inputs, the bank used by burst_hold.py), d = 9 and 13, H = 50.
- Arms A (standard), B (hold) and C (split, equal duration).
- Waveforms W1_native (plateau) and W2_native (onset).
- Both bases Z and X, 1024 shots per impact, arm and basis.
- Endpoint: block failure (any tracked observable wrong), pooled over Z and X, as in V14.
Predictions:
- R1. Under W1, B < A and B < C at both distances, as in V14's main result.
- R2. Under both waveforms, pooled B ≤ 1.1 × C. Keeping the seam open is never what loses.
- R3. If B > A under W2 at d = 9 (a reversal), then C > A as well, with C/A ≥ B/A. The reversal is then a cost of the 50-round delay (exposure during the extra rounds), not of holding ZZ.
- R4. The excess of the delayed arms over A under W2 is larger in X than in Z, as V14's quiet-gate excess was mostly X.
2026-12-16 09:07 CST

## 2026-12-16 audit note (post hoc, disclosed)
The quiet-seam comparison at d=13, 15, 17 was computed AFTER the circuit counts were read.
Model (no seam faults, background report flip 0.0092–0.0093, exact ML, 20k shots) vs PC quiet-seam informed circuit:
d13 H0 .0070 vs .0078; H5 6.4e-4 vs 6.3e-4; d15 H0 .0028 vs .0033; H5 2.3e-4 vs 2.5e-4; d17 H0 .0011 vs .0012.
The earlier V15 draft's "1.5–2.6x above" figure compared against a model column without the background report rate, and was wrong.

## 2026-12-16 R-test result, Mac quarter bank (read after R1–R4 were logged at 09:07 CST)
d=9, H=50, impacts 0,4,...,252 (64), 1024 shots, block failures (any observable):
W1: A 707 (Z383/X324), B 350 (55/295), C 667 (370/297). W2: A 118 (14/104), B 196 (9/187), C 203 (18/185).
R1 pass pooled (bootstrap 99%); in X alone B=C (tie). R2 pass (W2 bootstrap 91%). R3 pass: B/A 1.66, C/A 1.72. R4 pass: X excess 83/81 vs Z -5/+4.
Rows: counts/rtest_mac_d9_H50.txt. PC full bank (d=9,13) still sealed.

## 2026-12-16 R-test result, PC full bank (rows sha256 42e53b20…6057; read after R1–R4 and after the Mac quarter result)
Block failures, H=50, 256 impacts x 1024 shots, A/B/C:
d9  W1: Z 1331/165/1420  X 1401/1502/1421  pooled 2732/1667/2841
d9  W2: Z 46/39/90  X 311/816/695  pooled 357/855/785
d13 W1: Z 295/1/276  X 107/36/29  pooled 402/37/305
d13 W2: Z 1/0/1  X 8/11/11  pooled 9/11/12
R1 PASS pooled at both d (bootstrap 100%); note d9 W1 X alone: B worst by ~7%.
R2 PASS on point estimates (d9 W2: 855 <= 863.5; bootstrap 58%; d13 W2 68%).
R3 FAIL at d9: B/A 2.39 > C/A 2.20 (C>=B in 7% of resamples). Reversal is mostly delay, but holding adds ~9% beyond splitting.
R4 PASS: X excess 505/384 vs Z -7/+44.
The Mac quarter-bank R3 "pass" did not survive the full bank. Mac vs PC on the same 64 impacts agree within sampling noise.

## 2026-12-16 Seam-fault theory checks (not pre-registered)
The exact-ML holds in Table S (tab:scr) and Fig. scaling were computed to test the refresh-genie converse,
the window-parity bound and the third-time-law conjecture. They were not predicted in advance and are reported as
numerical checks. A first pass used ffdecoder.py, whose per-operator update drifts at strong bias (NaN above
bias ~0.6). All reported values were recomputed with fflayer.py, which matches brute-force enumeration to 1e-5 at
biases up to 0.9 (m=4, p=0.05). Points computed by both before the drift agree (m=2: 350 vs 350; m=6: 537 vs 541).
Every number already in V15 used fflayer.py.

## 2026-12-16 09:55 UTC: seam-chain hardware predictions registered

SHA-256 over PREDICTIONS.md, grid_results.tsv, seamchain.py, chain_ml.py, evaluate.py, grid_exp.py, analyze.py (concatenated in that order): `7729253ea4fb2a754b10cf5b847ddfba9e9c0e01c0fe8f7ae2067e0067f2e53a`. 36 cells. Registered before any hardware data exists. Pass criteria are in experiment/PREDICTIONS.md. The git commit adding this entry, on the private branch pacer-journal, fixes the time.
