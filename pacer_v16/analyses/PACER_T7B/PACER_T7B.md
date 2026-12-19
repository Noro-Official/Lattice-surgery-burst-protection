# PACER T7B | How detector deletion changes logical protection

Exploratory analysis of the frozen distance-nine T7 control. The original T7 verdict remains unresolved. These experiments use only quiet trajectories in the Z preparation, with the second logical flow as the endpoint. No physical burst outcomes were regenerated. Source commit f2a3c860c487cf09378482c93a987d06c40d578c. The driver and freeze hashes match the supplied interim report. The held circuit comes from the earlier T6 package and uses the M1 schedule and background. T7 amendment 2 requires seed agreement, and explicitly does not require bitwise agreement with historical M1 across runtimes.

## Why matched counts fail

For detector matrix H, logical bit row l and retained syndrome map A, define

    d(A) = min {wt(f) : Hf in ker A, lf=1}.

The identity follows directly from AHf=0. It applies to any linear compression, including coordinate deletion. A new ambiguity appears exactly when a logically odd fault syndrome lies in ker A. A proposal preserving distance d must avoid every such syndrome of cost below d. Equal rank loss gives no such assurance. In a graphlike representation each deleted detector can terminate an error chain. A chain with a logical label from an omitted detector to a physical boundary may now be invisible even if no path across the entire patch was taken. For mixed faults one must also examine hyperedges.

At distance nine the frozen T7 target control includes y=12. For example the original circuit has a three-edge path from the omitted target through (30,14,67) and (28,16,67) to the logical boundary. T7.json records the projected path probabilities. T6 target coordinates reached only y=6. An independent check using Stim shortest_graphlike_error returned 9 for full, 9 for the ZZ cut, 6 for T6 and 3 for T7. These are graphlike lengths only. The boundary search counts in audit.log are projected simple-edge walk counts, not counts of all physical faults. The ZZ cut can change logical reliability despite preserving the global minimum.

For higher distances the frozen target coordinates reach y=16 at d=13 and y=20 at d=15. A same-round chain of diagonal data flips from such a missing Z check toward the upper edge requires (2d-y)/2=5 steps in both cases. This is a geometric candidate for an upper bound. Verify it in the generated circuits before reporting it as a measured distance.

## A physically important distinction between two ways to remove 500 bits

For a track with 51 consecutive temporal differences, dropping the first 50 leaves an open interval. Replacing the 51 differences by their XOR also removes 50 bits, yet retains the parity between the reports immediately before and after the interval. The latter projection rejects any odd number of endpoints on that track. It allows even endpoint sets and may produce high degeneracy. Its nullspace is not nested inside the original deletion nullspace. Neither view automatically dominates the other.

Tested on the original ten T7 coordinates by compressing rounds 19 through 69 inclusive. This restored graphlike distance nine but still caused 42 failures in 2048 quiet trajectories. A second construction paired consecutive differences over rounds 19–68 on 20 target tracks, including the original ten. It removes 500 bits and leaves only two-round intervals. It changes both grouping and spatial support, so differences cannot be attributed to interval length alone.

| Quiet view | Second Z flow errors per 2048 | Percent |
|---|---:|---:|
| Full | 0 | 0 |
| Original T7 target deletion | 101 | 4.932 |
| Same ten tracks, long interval XOR | 42 | 2.051 |
| Twenty tracks, adjacent pairs | 1 | 0.049 |

Paired long-interval versus deletion discordance was 69 corrected and 10 introduced, exact two-sided p=5.54e-12. Both runs used the same background sampler seed and batch schedule. Correlated PyMatching was rebuilt separately for each view using the transformed detector declarations. The short-pair control is exploratory and has a wide interval. One versus zero does not show quiet equivalence. Reuse of identical quiet trajectories and adaptive design choices require fresh confirmation.

## Lower bound under the quiet detector error model

The B circuit admits a Stim independent error model without approximate disjoint errors or hyperedge decomposition. Retain independent mechanisms with at most two detector endpoints, project surviving detector labels and keep logical bit 1. Merge independent errors with identical projected detector and bit labels by XOR. Grant an oracle all unused mechanisms. For each edge-disjoint logically odd path, additionally reveal the chosen edge vector up to its global complement. Both orientations have identical retained syndrome and opposite bit. The remaining error probability per path is

    e_j = 0.5 sum_x min(P_j(x), P_j(complement x)).

Independent path variables have independent orientation posteriors under this oracle. The parity risk is [1-product_j(1-2e_j)]/2. It is a lower bound for any detector-only decoder. Shared vertices do not spoil the argument because the oracle grants per-path information and the independent edge variables are disjoint. The bound applies only to the specified noise and observations.

Greedily packing 154 three-edge paths gives a T7 target-control floor of 0.00189748 (0.18975%). This alone exceeds the supplied full quiet point estimate of 0.0071875% by about 26.4 times. It does not account for the entire observed 5.63%. The analogous T6 packing yields 0.000003436. Different lower bounds cannot order the true optimal risks. No full-model radiation certificate follows.

## General statistical identity

Write m(s)=Pr(Y=0,s)-Pr(Y=1,s) for a logical bit Y. For any deterministic compression g, the increase in optimal bit error is exactly

    R*(g(S))-R*(S) = sum_z min(sum_{g(s)=z} max(m(s),0), sum_{g(s)=z} max(-m(s),0)).

Proof. Bayes risk is (1-sum_s |m(s)|)/2. Group by z and use (a+b-|a-b|)/2=min(a,b). Equality to zero holds exactly when no positive-mass fiber contains opposing strict decisions. For a practical decoder the observed difference also includes the change in decoder excess risk. Thus the ablation cannot by itself measure optimal information loss. This elementary identity is used as an analysis tool without claiming priority.

## Confirmation design

Retain the original analysis. Before examining new burst outcomes, fix the short-pair design, a shifted adjacent-pair control and quiet risk tolerance. Verify graphlike and hyperedge witnesses, inspect low-weight multiplicity and estimate quiet risks on fresh trajectories. Test predefined equivalence with adequate precision. Use independent impact banks for the subsequent burst comparison. Preserve the original T7 target deletion as a positive control for severe information loss. A further comparison should vary block length at fixed spatial support and fixed number of retained linear combinations. Report arm-specific risk and paired contrasts rather than attributing an entire gap to a microscopic cause.
The adjacent-pair graphlike distance was nine as well.
