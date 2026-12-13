# M1 — Equal-duration mechanism isolation

## Frozen comparison

Four schedules implement the same logical CNOT: A standard ZZ→XX; B extends ZZ by 50 rounds; C inserts 50 separate-patch memory rounds between ZZ and XX; D adds 50 post-gate memory rounds. B, C, and D each receive 50 extra rounds. The primary mechanism ratio is `P(B failure) / P(C failure)`.

The circuits passed noiseless CNOT-flow and detector/logical parity checks before outcomes were sampled. Impacts are matched across distances using pooled quantiles of log10 peak delivered dose and reused across all four arms and both bases.

## Results

| d | Base A failures / shots | B failures | C failures | D failures | Primary B/C risk ratio [99% familywise CI] | Decision |
|---:|---:|---:|---:|---:|---:|---|
| 9 | 26726 / 5,120,000 | 15671 | 27517 | 30788 | 0.5695024893702075 [0.4265, 0.7562] | MERGE_SPECIFIC_BENEFIT_SUPPORTED |
| 11 | 9970 / 5,120,000 | 2618 | 7669 | 10400 | 0.3413743643239014 [0.1783, 0.6605] | MERGE_SPECIFIC_BENEFIT_SUPPORTED |
| 13 | 6062 / 5,120,000 | 411 | 5000 | 6236 | 0.0822 [0.03508, 0.3252] | MERGE_SPECIFIC_BENEFIT_SUPPORTED |
| 15 | 6628 / 5,120,000 | 62 | 6237 | 6661 | 0.009940676607343274 [0.003379, 0.05253] | MERGE_SPECIFIC_BENEFIT_SUPPORTED |
| 17 | 4822 / 5,120,000 | 8 | 4635 | 4871 | 0.001725997842502697 [0, 0.01135] | MERGE_SPECIFIC_BENEFIT_SUPPORTED |

## Distance and basis checks

Descriptive log(B/C) slope: `-0.756713012645917` per distance unit; 95% interval `[-0.9535161257644689, -0.6040399452220193]`; valid whole-impact bootstrap draws 19,662/20,000.
- d=9: B observed fewer failures than C on 144/256 impacts; B had more on 96/256; ties 16. Z and X basis ratios are in the result JSON.
- d=11: B observed fewer failures than C on 121/256 impacts; B had more on 88/256; ties 47. Z and X basis ratios are in the result JSON.
- d=13: B observed fewer failures than C on 83/256 impacts; B had more on 51/256; ties 122. Z and X basis ratios are in the result JSON.
- d=15: B observed fewer failures than C on 37/256 impacts; B had more on 19/256; ties 200. Z and X basis ratios are in the result JSON.
- d=17: B observed fewer failures than C on 27/256 impacts; B had more on 3/256; ties 226. Z and X basis ratios are in the result JSON.

## Scope and reproducibility

The M1 freeze fixes the waveform, background, decoder, impact banks, dose-matching algorithm, sample count, seeds, contrasts, and analysis. The initial sample is fixed at 10,000 trajectories per impact, basis, and arm. If data are too sparse at a distance, that result remains inconclusive under this freeze; a later precision top-up must use a separately frozen amendment or confirmation study.

Original frozen outcomes are stored in `results/m1_equal_duration_d{9,11,13,15,17}.json`; source, freeze, selection, and validation hashes accompany each output. This report is created only after all five distance outcomes are complete.
