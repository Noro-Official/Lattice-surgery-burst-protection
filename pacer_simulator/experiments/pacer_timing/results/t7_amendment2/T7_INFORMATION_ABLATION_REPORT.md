# T7 — Full M1 temporal-information ablation

## Design

T7 reuses the selected M1 impact banks and event trajectory seeds at d=9, 13, and 15 under the unchanged M1 background and radiation channels. It compares the full B hold decoder with a decoder that cannot observe the 50 late ZZ rounds on newly activated seam tracks, an equal-count target-interior Z-check deletion, and the full C separate-wait decoder. The same held physical trajectories are decoded by all three B decoders.

The quiet cells use the same M1 background with all event-dependent channels set to zero. The burst cells retain the complete M1 relaxation, dephasing, reset, and state-conditioned report channels. The synthetic T6 report-error channel is not used.

Amendment 2 follows two failed attempts to reproduce one archived M1 histogram bit-for-bit. Run 1 produced partial burst checkpoints but no accepted complete task; run 2 stopped at the replay gate before outcome shards. The original M1 d=9 outcomes do not carry a Stim build or CPU fingerprint, so cross-runtime equality is not a valid launch gate. Amendment 2 requires exact same-run repeatability, reuses M1 event-bank labels and trajectory seeds, and compares all decoders on each T7-generated shot batch. Both earlier attempts remain separately audited and excluded.

Each reduced decoder is rebuilt from the corresponding M1 background circuit after omitting only selected `DETECTOR` declarations. The physical circuit and channel trajectory are unchanged; sampled detector records are projected onto retained detector IDs. D0C receives no event identity or burst dose.

The primary endpoint pools Z and X bases and counts any-output failures. Uncertainty uses 20,000 whole-event paired bootstrap replicates. Per-distance intervals are Bonferroni-adjusted for three distances. T6's Z-basis second-output endpoint is also reported. The result applies to this specified decoder and does not establish a decoder-independent lower bound.

## Results

| d | B full | B ZZ cut | B matched control | C full | ZZ cut − full (pp, familywise CI) | Gap erased (familywise CI) | Decision |
|---:|---:|---:|---:|---:|---:|---:|---|
| 9 | 0.3066% | 0.5605% | 4.421% | 0.5374% | 0.254 pp [0.117, 0.437] pp | 1.1001354325376673 [1.042, 1.229] | UNRESOLVED_UNDER_FROZEN_RULE |
| 13 | 0.007988% | 0.09834% | 0.4562% | 0.0977% | 0.0904 pp [0.0207, 0.193] pp | 1.007184846505552 [0.956, 1.046] | UNRESOLVED_UNDER_FROZEN_RULE |
| 15 | 0.001367% | 0.1204% | 0.237% | 0.1219% | 0.119 pp [0.0268, 0.26] pp | 0.9870382372002592 [0.928, 1.037] | UNRESOLVED_UNDER_FROZEN_RULE |

## Seed reuse and paired comparisons

- d=9: frozen M1 event seeds were reused; full, cut, and control decoders share each T7-generated physical sample. Historical bitwise count equality is not claimed. ZZ-cut minus full is 0.254 pp [0.117, 0.437] pp; specificity (ZZ cut minus matched control) is -3.86 pp [-4.39, -3.41] pp; matched-control minus full is 4.11 pp [3.71, 4.61] pp.
- d=13: frozen M1 event seeds were reused; full, cut, and control decoders share each T7-generated physical sample. Historical bitwise count equality is not claimed. ZZ-cut minus full is 0.0904 pp [0.0207, 0.193] pp; specificity (ZZ cut minus matched control) is -0.358 pp [-0.586, -0.171] pp; matched-control minus full is 0.448 pp [0.298, 0.658] pp.
- d=15: frozen M1 event seeds were reused; full, cut, and control decoders share each T7-generated physical sample. Historical bitwise count equality is not claimed. ZZ-cut minus full is 0.119 pp [0.0268, 0.26] pp; specificity (ZZ cut minus matched control) is -0.117 pp [-0.244, 0.0372] pp; matched-control minus full is 0.236 pp [0.19, 0.316] pp.

Quiet-control results and the T6-matched Z-basis observable are in `results/t7_amendment2/t7_information_ablation_analysis.json`. Per-event counts and exact paired shot-discordance counts are in the range-shard files under `results/t7_amendment2/`.

## Scope

T7 tests whether the late seam detector information is used by the M1 D0C decoder under the frozen physical channel. It does not show that no other decoder could recover the same information, and it does not prove a decoder-independent separation for the full radiation model.
