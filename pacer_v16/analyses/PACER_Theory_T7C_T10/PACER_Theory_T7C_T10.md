# Preserving temporal distance can cost much less than preserving a logical decision

**PACER technical note | T7C through T10 | Exploratory, December 2026**

The most useful distinction is between three requirements. A circuit can retain its shortest undetectable logical path length, retain the optimal logical decision for every syndrome, or retain practically acceptable average risk. These requirements lead to different designs. The first two have exact answers for an isolated family of lattice-surgery report tracks. The full circuit supports a separate, more limited path analysis.

## 1. Circuit results and scope

The held Z-preparation CNOT uses the M1 schedule and background circuit with 50 added ZZ rounds. The study driver and freeze from commit f2a3c860c487cf09378482c93a987d06c40d578c match the two supplied SHA-256 digests. The generator verifies the frozen CNOT source hash. The accelerated text emitter reproduces the archived distance-nine T6 circuit byte for byte. Distances 13 and 15 use the same emitter. They have not been independently compared byte for byte with original runner circuits.

| Projected view of the second Z flow | d=9 | d=13 | d=15 |
|---|---:|---:|---:|
| Full | 9 | 13 | 15 |
| Frozen late ZZ cut | 9 | 13 | 15 |
| Frozen target control | 3 | 5 | 5 |
| Target endpoint XOR | 9 | 13 | 15 |
| Adjacent-pair XOR | 9 | 13 | 15 |

Entries are minimum graphlike weights for logical bit 1. These are upper bounds on unrestricted fault distance. They are not proofs that shorter combinations involving hyperedges are impossible. Each modified view removes 50(d+1) binary coordinates. Endpoint XOR replaces 51 successive differences by one at each frozen target site. The pair design combines 25 adjacent pairs per track on twice as many sites. It changes spatial coverage as well as spacing.

A fault vector f yields detector vector Hf and logical label lf. For a linear compression A the exact distance in the chosen fault class is

$$d(A)=\min\{|f|:\ell f=1,\ Hf\in\ker A\}.$$

Thus checking whether a compression preserves distance D means excluding every syndrome of a logically odd fault of weight below D from its kernel. This criterion also applies to nonlinear restrictions on allowed fault combinations, provided the minimization respects those restrictions.

For the numerical search, project each independent detector error model mechanism through A, cancel repeated labels modulo two and keep mechanisms with at most two remaining detector endpoints. Connect single endpoints to a common boundary. Lift each vertex to two copies recording accumulated logical parity. A shortest path between opposite copies gives an odd walk. The search checks the boundary and all endpoints of internal logical-label-changing edges, since every internal odd cycle must traverse one. Integer witnesses appear in the .paths files and coordinates in verify.log. The target control provides a different and shorter route to a boundary at every distance. Removing late seam detectors can change risk without reducing the global graphlike minimum.

## 2. Quiet logical error certificates

Use the undecomposed independent Stim background detector error model. For the following lower bounds, retain only mechanisms with at most two endpoints before projection, and reveal the remaining mechanisms to an oracle. Merge independent faults with identical projected labels by taking their XOR probability. Select edge-disjoint logically odd paths. Vertices may overlap.

| d | Shortest projected boundary paths in this subgraph | Paths packed | Quiet logical risk lower bound |
|---|---:|---:|---:|
| 9 | 616 | 154 | 0.00189748086 |
| 13 | 9,856 | 154 | 0.00000861053 |
| 15 | 6,528 | 102 | 0.00000480019 |

For path j let P_j be its product distribution. Reveal all unused faults and each path string up to a complete complement. Complementing preserves the retained syndrome and reverses the logical label. The error for the remaining orientation is

$$e_j=\tfrac12\sum_x \min(P_j(x),P_j(\bar x)).$$

Since independent paths remain independent under the separate revelations, the mean absolute posterior bias of the XOR is the product of mean absolute biases. The oracle risk is

$$R_{\rm oracle}=\tfrac12\left[1-\prod_j(1-2e_j)\right]\le R^*_{\rm detectors}.$$

The packing is greedy. It gives a feasible certificate, not a maximum. The counts describe merged edge sets, not gate-fault multiplicities. The bound applies to the target control, quiet circuit and second Z flow only. Smaller lower bounds at larger distance do not order actual risks.

## 3. Probability-weighted criterion for decision preservation

For full syndrome s, write b(s)=P(Y=0,s)-P(Y=1,s) for one logical bit Y. For each compressed value z let B+ and B− be the sums of the positive and absolute negative parts of b over the fiber. The increase in Bayes risk is exactly

$$R^*(g(S))-R^*(S)=\sum_z\min(B_+(z),B_-(z)).$$

Proof. Before compression, optimal risk is half of one minus the sum of absolute signed masses. After compression the absolute value is taken after summing within each fiber. Subtract and apply the triangle inequality with equality conditions. The expression also gives an exact finite optimization objective for arbitrary discrete error distributions. For a vector of logical labels under block loss, replace each fiber penalty by the sum of the separate maxima of the joint class masses minus the maximum of the summed masses. Zero penalty requires a common maximizer throughout the fiber.

For any implemented decoders the measured risk change equals this Bayes penalty plus the difference of decoder excess risks. The supplied T7 differences alone cannot identify these two contributions. For distribution shift of total variation at most epsilon, each fixed-view optimal risk changes by at most epsilon, because every decision loss lies in [0,1]. A difference in risks therefore changes by at most twice epsilon. This gives a robustness criterion only when the distribution discrepancy can itself be bounded.

## 4. A sharp rank theorem for isolated seam reports

Consider m tracks with n reports each, n odd and at least three. The independent binary errors are x_jt. Track j supplies n−1 successive XOR differences Hx_j. The required bit is the XOR of the first errors across tracks. All linear maps below act on these differences over GF(2). Cost is transmitted rank, measured in independent binary symbols. Only report faults are allowed.

**Theorem 1.** At rank k between zero and m(n−1), the maximum attainable restricted distance is min(n,k+1).

**Proof.** A complete track of n flips is always invisible and logically odd. For compressed syndrome matrix F of rank k, choose a column basis. Every nonbasis column gives a dependency of weight at most k+1 with basis columns. These dependencies span the kernel. The logical bit cannot vanish on all of them because a complete track is logically odd. This proves the upper bound. To attain distance D, transmit the XOR across tracks of each of the first D−1 temporal differences. An invisible logically odd error must then have odd aggregate report parity at each of the first D times, requiring at least D flips. One track flipped for exactly those D times attains D. If rank remains, append independent rows. For D=n a complete track still attains the bound. QED.

**Theorem 2.** At minimum rank n−1 preserving distance n, every admissible linear sketch is equivalent, up to invertible output mixing, to taking differences of cross-track XORs following track-specific permutations of report positions 2 through n. Position 1 must align across all tracks.

**Proof.** Restrict the compressed matrix to any track. A nonconstant null string or its complement would be a logically odd string of weight below n. Thus this restriction has precisely the constant kernel, rank n−1, and is onto. Use the first track as a reference. For any single column of another track choose a reference preimage of the same syndrome whose logical bit is opposite. The combined fault is logically odd, so the reference preimage must have weight at least n−1. It cannot have weight n since the column is nonzero. Its complement is consequently a unit vector with the original logical bit. Thus every column aligns with one reference column of the same bit label. Distinct columns within a track are necessary because for n≥3 no two-position vector is constant. This proves the permutation description. Conversely the aligned XOR construction preserves distance by Theorem 1. QED.

There are ((n−1)!)^(m−1) such kernels after fixing the first track as reference. For independent identical report errors of probability p, define

$$Q_m(p)=\tfrac12[1-(1-2p)^m],\qquad E_n(p)=\Pr\{\mathrm{Bin}(n,p)>n/2\}.$$

Then every minimum-rank distance-preserving sketch has the same exact optimal risk

$$R_{\min\ rank}=E_n(Q_m(p)),\qquad R_{\rm full}=Q_m(E_n(p)).$$

The first decoder takes the majority decision after spatial XOR. The second combines independent temporal decisions. These expressions assume 0<p<1/2 and identical independent errors. For fixed m,n as p tends to zero, the leading majority-tail term gives

$$\boxed{\frac{R_{\min\ rank}}{R_{\rm full}}\sim m^{(n-1)/2}}.$$

The exponent in p survives compression. Its leading coefficient can deteriorate enormously. For m=10, n=9, p=0.005 the actual ratio is 6,909.56 and its limiting value is 10,000. These are model predictions, not measured CNOT risks.

## 5. Exact losslessness under independent transient noise

**Theorem 3.** Suppose each track has positive finite log odds w_t=log((1−p_t)/p_t), no weighted sign ties, and every report is pivotal for its weighted majority. All errors have full support and are independent. Every fixed linear sketch preserving the exact Bayes risk must have rank m(n−1).

**Proof.** With signs z_t=(−1)^{x_t}, the optimal orientation decision on one track is z_1 times sign(sum w_t z_t). This expression is invariant under a global sign reversal and depends only on the differences. The joint decision is the product of the track decisions. Every kernel translation of a lossless linear sketch must preserve this decision for every input by strictness and full support. Varying tracks independently forces the ratio of translated to original decisions to be constant on each track. For weighted majority alone, this implies that the input sign flips take that function to itself or its negative.

Under the uniform measure on sign vectors, the correlation of weighted majority with coordinate i is positive whenever that coordinate is pivotal, by monotonicity. If the translated majority is multiplied by a constant sign, changing variables in that correlation shows that every coordinate must be multiplied by that same sign. Hence only the identity and global complement are possible on each track. Both are zero translations on differences. The syndrome sketch therefore has trivial kernel. QED.

For the T6 synthetic probabilities p_i=(4/25)exp[−(i+2)/30], the odds are (25/4)z^(i+2)−1 with z=exp(1/30). A tie would give equal products of these factors over two disjoint groups. The polynomials differ, either in constant term or at the lowest positive exponent. Since z is transcendental by the Hermite–Lindemann theorem, equality is impossible. The supplied transient.py constructs a pivotal sign assignment for every coordinate at n=9,11,13,15,17 and n+50. The smallest numerical slack exceeds 1.69 log-odds units. These are high-precision numerical witnesses, not interval-certified arithmetic. Homogeneous odd tracks satisfy the assumptions immediately. The theorem does not require full rank for approximate losslessness, for correlated faults or for nonlinear processing.

## 6. Hardware restrictions and sequential processing

If the m tracks are partitioned into g independent hardware groups and each transmitted linear parity is local to one group, preserving distance n takes exactly g(n−1) symbols. Each group alone must withstand a complete-track ambiguity, giving the lower bound by Theorem 1. Groupwise temporal differences of spatial XORs attain it. If each output can touch at most b tracks without fixed groups, counting track incidences gives a lower bound ceil(m(n−1)/b). Partitioning gives an upper bound ceil(m/b)(n−1). These are counts of transmitted binary outputs in a nonredundant architecture, not synthesized wire counts.

For homogeneous errors there is a different problem. A deterministic sequential controller reads one vector of m differences per time step, knows the clock, and produces the single optimal joint decision at the end. Logic complexity is unrestricted. State is measured between time steps. The following exact width calculation does not assume linear processing.

Anchor each reconstructed track's first bit to zero. After l reports let k be its count of ones and b the last reconstructed bit. Let r=n−l and t=(n−1)/2. The remaining differences specify a relative suffix of weight h in 0 through r. If b=0 the final track decision is [h≥t+1−k]. If b=1 it is the complement of [h≥k+r−t]. Clip thresholds to 0 through r+1 and treat the two constants as opposite signs of one function.

Let c be the number of distinct realizable suffix functions up to complement, and u the number of those classes available with only one sign. The number of distinct joint residual functions is exactly

$$W_l=2c^m-u^m.$$

Indeed, distinct tuples of unsigned classes cannot give the same XOR because the suffixes can vary independently. Each tuple admits both output signs unless every class has only one sign. Distinct residual functions require distinct states, and storing their equivalence class suffices because appending a difference gives a well-defined next residual function. Thus the exact memory is ceil(log2 max_l W_l). stream.py checks this by exhaustive prefix and suffix enumeration on three small cases.

| m | n | Raw linear symbols | Minimum distance-preserving rank | Exact sequential state bits | Simple counter implementation |
|---:|---:|---:|---:|---:|---:|
| 10 | 9 | 80 | 8 | 25 | 50 |
| 10 | 59 | 580 | 58 | 51 | 70 |
| 14 | 13 | 168 | 12 | 41 | 70 |
| 16 | 15 | 224 | 14 | 49 | 80 |

The counter implementation stores one running bit and ceil(log2(n+1)) count bits per track. Exact minimal-state logic may be expensive. This is neither a timing closure result nor an FPGA resource estimate. State, communication and input bandwidth are separate resources. The sequential table does not extend directly to nonuniform weights.

## 7. Exhaustive verification and application to the paper

For m=2,n=5,p=0.05, frontier.py enumerates every binary kernel in the eight-dimensional syndrome space by reduced row echelon form. It computes the risk from the joint probability of all 1,024 fault strings and groups syndromes by exact cosets. All 417,199 kernels satisfy the predicted distance upper bound and the frontier attains it at every rank. Exactly 24 rank-four kernels preserve distance, as predicted. The minimum achievable risk subject to distance five falls from 0.00739842 at rank four to 0.00231357 at rank eight. frontier.csv supplies optimal kernels in bit-packed integer form. This solves this instance, not the unrestricted intermediate-rank problem.

For the burst paper, keep the frozen T7 unresolved verdict. The target control admits a shorter logical path at every studied distance. That is direct evidence against treating it as a comparable information intervention. For T7D, freeze both XOR maps before fresh event outcomes, quantify quiet risk and decoder changes, and apply them to paired physical trajectories. Both alternatives retain graphlike distance, but the earlier quiet pilot already showed that this does not ensure acceptable risk. No new full-channel burst simulation is reported here.

The rank, decision and memory results concern a reduced model. They are candidates for a separate theory section or note. They do not establish that all real QEC detectors must be retained. Prior work on syndrome collapse and linear sketches makes a priority claim premature. Relevant starting points are [Chamberland et al.](https://arxiv.org/abs/2208.01178), [linear sketching over GF(2)](https://arxiv.org/abs/1611.01879) and [Fourier sparsity and dimension](https://theoryofcomputing.org/articles/v015a011/). The strongest specific claim to check for priority is the rigidity of the minimum-rank sketch for parity of repetitions and its exact risk coefficient.

## Reproduction

Use Python 3 with NumPy and Stim 1.15.0, a C++17 compiler and a POSIX shell. Run bash reproduce.sh in the extracted folder. The script writes circuit and detector intermediates locally. Allow about 1 GB free. For the isolated results alone run frontier.py, stream.py and transient.py. The frozen T7 driver is included for inspection and mask provenance, not as a stand-alone simulation pipeline. In scaling.csv the stream_lower and stream_upper columns are elementary bounds. stream.csv contains the exact sequential width computation. In .paths files the second column selects full, seam deletion, target deletion, endpoint XOR and paired XOR in order from 0 to 4. The third column gives weight and subsequent integers encode twice the detector index plus logical parity, with the detector count reserved for the boundary.

The controls.py adapter implements variants 3 and 4 for the Z circuits. On 32 random binary record strings per distance, direct Stim detector conversion on each projected circuit agreed exactly with postprocessing the full detectors, including unchanged logical labels. This validates the linear transformations only. For a future physical replay, first verify the original background circuit ordering, then build a fresh decoder from Projection.project(background), sample the unmodified physical circuit, and decode Projection.transform(detectors). Do not apply the supplied Z indices to X runs.
