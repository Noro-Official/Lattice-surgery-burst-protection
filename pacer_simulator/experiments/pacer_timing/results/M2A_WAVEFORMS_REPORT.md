# M2A waveform study

Primary comparison: B hold-ZZ versus C separate-wait, pooled over Z/X at equal shot exposure. Intervals use 20,000 whole-impact bootstrap replicates with familywise Bonferroni confidence across 12 contrasts. They do not include a second within-impact shot-noise layer.

| d | Waveform | B/C risk ratio | Familywise interval | B failures | C failures | Decision |
|---:|---|---:|---|---:|---:|---|
| 9 | W1_native | 0.5713 | [0.32971, 0.93387] | 8265 | 14467 | benefit |
| 9 | W2_native | 1.0156 | [0.92299, 1.1061] | 4097 | 4034 | unresolved |
| 9 | W3_peak_matched_to_W1 | 0.68829 | [0.44785, 0.93741] | 13136 | 19085 | benefit |
| 9 | W3_integrated_channel_mass_matched_to_W1 | 0.78958 | [0.5814, 0.99785] | 7959 | 10080 | benefit |
| 13 | W1_native | 0.043754 | [0.01735, 0.20026] | 193 | 4411 | benefit |
| 13 | W2_native | 0.8481 | [0.45212, 1.6] | 67 | 79 | unresolved |
| 13 | W3_peak_matched_to_W1 | 0.062632 | [0.020841, 0.26007] | 446 | 7121 | benefit |
| 13 | W3_integrated_channel_mass_matched_to_W1 | 0.095018 | [0.034147, 0.44086] | 185 | 1947 | benefit |
| 15 | W1_native | 0.012903 | [0.0021836, 0.60783] | 20 | 1550 | benefit |
| 15 | W2_native | 0.375 | [0.043478, 2.2857] | 9 | 24 | unresolved |
| 15 | W3_peak_matched_to_W1 | 0.02224 | [0.0029754, 0.72148] | 56 | 2518 | benefit |
| 15 | W3_integrated_channel_mass_matched_to_W1 | 0.036735 | [0.006618, 1.3706] | 27 | 735 | unresolved |

W1/W2 preserve the native P1 row-amplitude conventions. W3 is phenomenological and uses a frozen infinite-support envelope normalizer; finite circuit horizons truncate its tail.

## Realized finite-window W3 channel mass

| d | Schedule | Envelope W3/W1 | Realized channel-mass ratio range |
|---:|---|---:|---:|
| 9 | A_standard | 0.89145 | [0.89145, 0.89145] |
| 9 | B_hold_ZZ | 0.98604 | [0.98604, 0.98604] |
| 9 | C_separate_wait | 0.98604 | [0.98604, 0.98604] |
| 13 | A_standard | 0.93881 | [0.93881, 0.93881] |
| 13 | B_hold_ZZ | 0.99087 | [0.99087, 0.99087] |
| 13 | C_separate_wait | 0.99087 | [0.99087, 0.99087] |
| 15 | A_standard | 0.9527 | [0.9527, 0.9527] |
| 15 | B_hold_ZZ | 0.99259 | [0.99259, 0.99259] |
| 15 | C_separate_wait | 0.99259 | [0.99259, 0.99259] |

W4 remains a separate, pending model-derived study.
