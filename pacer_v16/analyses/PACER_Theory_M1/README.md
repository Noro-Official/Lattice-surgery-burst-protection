# PACER T1–T5 | A selective change in temporal distance
Exploratory analysis of M1, Noro-Official/Lattice-surgery-burst-protection commit 86a7b5b6800bc9f67d33d64875dcf535d470cb19. No new Monte Carlo gate trajectories. The circuit generator, background injector, surgery sampling module and p1.py match the corresponding M1 SHA-256 values. The source subset in src comes from a local legacy snapshot. Only structural extraction uses it here. The simulation pipeline is not bundled in full.

## Reproduce
From the extracted directory with Python 3, numpy, scipy and stim installed, run

    export M=. PYTHONPATH=.
    python3 extract.py
    python3 bounds.py
    python3 diagnostic.py

extract.py intercepts circuit emission and compares all 40 files with the stored answers. Each d{d}{arm}{basis}.json stores the d+1 ZZ paths followed by d+1 XX paths. Concatenate paths to index the sparse H_columns and L_masks in order. These are restricted measurement-record matrices. probes gives detector count and logical bitmask for one individual record flip of each type. circuits.py offers a slower independent Stim m2d check via check(d,arm,basis). Its script skips existing JSON. stim.log records checks performed before packaging. Counts arrays have axes impact, schedule A–D, basis Z/X, bitmask 0–3. The original result JSON and freeze are included. No registration is claimed for this analysis.

## Proposition 1. Exact restricted distances
Index the new Z plaquettes at ZZ activation by j, and their readout rounds by t. Restrict faults to classical flips of these MR reports. For a run of n rounds the detector map on each track is (x1+x2,...,x[n-1]+xn) over GF(2). The first reported value enters the ZZ frame parity. Different tracks have disjoint detector supports. For the new X plaquettes at XX activation the analogous statement holds in the X basis. The code verifies the incidence and observable columns directly on each generated schedule.

A null vector is constant on each track. A nontrivial change of the relevant second observable requires an odd number of complete tracks. Consequently the minimum weight in this restricted class is n, with d+1 minimum witnesses per relevant basis. In order (ZZ,XX), A,C,D have (d,d) and B has (d+50,d). This says nothing about the minimum over data faults, mixed paths or all gate faults. In particular B retains a length-d XX witness. The equal delay after the split cannot detect a complete earlier track because all additional detector rows annihilate it.

The actual Z observables are Z_C and Z_C Z_T a s2 c. X observables are X_T and X_C X_T s1 b. Here a and b are merge products, s1 and s2 are split reports and c is the ancilla Z readout parity. Mask 2 is therefore a second-flow-only failure. Several physical histories give that same signature. A single first seam flip changes one detector while a complete track changes none.

## Proposition 2. Exact genie risk on disjoint tracks
Condition on the event and reveal all other faults and the pre-report measurement record. Suppose residual independent classical errors along each chosen track have vector law P_j. Detectors leave the track vector x ambiguous up to complement. The MAP error for its orientation is

    e_j = (1/2) sum_x min(P_j(x),P_j(1-x)).

This is exact because each unordered pair is counted twice. The target is the XOR of orientations plus known terms. Conditional posterior biases multiply for independent tracks and independent syndrome blocks. Taking the expectation of their absolute product gives

    R_genie = [1 - product_j (1 - 2 e_j)] / 2.

Any decoder given only the same circuit detectors and event metadata has error at least this large on that bit. Average the conditional expression over the revealed information. Extra channels outside this model require rechecking the factorization. diagnostic.py checks the XOR expression by exhaustive enumeration on two heterogeneous tracks. bounds.py uses enumeration for d <= 17, and the binomial formula for longer uniform tracks.

For independent pre-MR background flip b=0.005 and subsequent conditional excess report errors eps_m, the net flip given clean bit m is (1-b) eps_m + b(1-eps_{1-m}). Both orientations have probability at least b(1-exp(-t/30)) when each plateau excess lies in [0,1] and t starts at 2. A final independent binary symmetric channel with that crossover can be factored out of each such binary report channel by rescaling its remaining probabilities. Reveal everything before that final channel. This gives the conservative envelope_floor_bound in summary.csv under the stated sampler assumptions. Background_only_bound instead assumes no excess reports. These values are too small for a separation. The actual event-resolved optimal decoder risk remains unknown. Never replace asymmetric probabilities by their arithmetic mean for a certificate.

## Diagnostic and limitation
For n odd and common q below 1/2, e_n is the upper binomial tail starting at (n+1)/2. Its leading term scales as n^(-1/2) [4q(1-q)]^(n/2) times a q-dependent constant by Stirling. The remaining tail relative to the first term tends to a geometric sum with ratio q/(1-q), by dominated convergence. At fixed even h and fixed 0<q<1/2, e_{d+h}/e_d tends to [4q(1-q)]^(h/2). The d+1 track XOR has the same limiting ratio since (d+1)e_d tends to zero. This is an asymptotic result under a homogeneous model only.

diagnostic.csv fits q independently to each C second-bit risk (masks 2+3), then predicts B using the isolated optimal repetition model. It grossly underpredicts B. This rejects its use as a complete quantitative account, without excluding a contribution from time-like errors. required_uniform_q in summary.csv instead inverts the C genie expression at B's observed rate. It is a sensitivity threshold, not a measured rate. Bootstrap intervals describe the net mask-2 contribution to the pooled risk difference, with 20,000 paired impact draws per distance. They do not identify fault causes.

## Decisive follow-up
On fresh paired impacts sample each physical circuit once and reuse identical records. For the held schedule, erase from the decoder only the additional temporal differences on the newly activated Z tracks, keeping the original first-round frame definition. Compare full versus ablated inputs with a decoder rebuilt for the marginal detector map. Also test a matched number of unrelated checks erased. Compare each to C. This isolates the value of available reports within B while leaving the quantum evolution fixed. A substantial B advantage after ablation would direct attention toward changes of physical fault propagation or other detector information. Avoid claiming that the ablated circuit equals C. For optimal-decoder separation obtain event-specific report probabilities and track-conditioned measurement bits, include additional mixed fault families if necessary, and compare like-for-like risk with uncertainty on fresh data.
