# Sequential NOR on Random and Smoothed Instances: source and verification

The paper is [`../Sequential_NOR_on_Random_and_Smoothed_Instances.pdf`](../Sequential_NOR_on_Random_and_Smoothed_Instances.pdf)
(Generated Computers, 2026). This folder holds what stands behind it.

- [`paper.tex`](paper.tex): the LaTeX source.
- [`verification/scripts/`](verification/scripts/): the programs that the proofs and remarks
  cite. Section 23 of the paper says what each one does and how to run it. Programs that are part
  of a proof work in exact rational or interval arithmetic.
- [`verification/referee-scripts/`](verification/referee-scripts/): programs that automated
  referees wrote to check sections of the paper; kept as a record.
- [`verification/exploration/`](verification/exploration/): records of searches that are not part
  of any proof, with their negative results.
- The Lean files for the deterministic lemmas of the embeddings are in
  [`../sequential-nor-lean/`](../sequential-nor-lean/).

## Results added in this version

- **Bounded-memory deduction (Section 22, new).** Sound deduction that remembers three values
  (the existential 3-pebble game on the formula that asserts a wrong output) refutes it in
  O(D log n) rounds, D the depth of the relevance-pruned iteration (Proposition 258), so it is fast
  wherever that iteration is. On unsmoothed random block bases the exact round counts grow
  linearly, about 1.5 to 2.1 times the number of blocks; Conjecture 259 states the linear lower
  bound. Proved toward it: a potential certificate (Lemma 260); the floor of the route defects
  never falls (Lemma 261); a held truth at a true-one position harms nothing beyond its readers
  (Lemma 262); the drop rule for a held truth at OR positions and a ladder lemma (Lemma 263); and
  **no deep bottleneck** (Theorem 264): a single truth h blocks below the output lowers the route
  depth by 2 or more with probability O(r(m)^h), r(12) < 0.46, uniformly in the length, under a
  hypothesis (W) on rare defect gaps (about 0.002 per block for m >= 12). Lemma 265 reduces the
  top of the circuit to two statements about single pebbles, which hold exactly in every run. The
  bottlenecks that the naive cut rule finds are artefacts: the exact value with the cut held
  equals the empty value on all four instances tested (Table 1). A **route table of one lie and
  one held truth** (Definition 266: seven kinds of moves, among them self-cuts, moves up and
  sideways, two forced lies and short bottlenecks), valued exactly in windows of 13 blocks at the
  output and 5 at the facts, has per-round deficit 0 on 16 of 17 test instances with noise 0 and
  T up to 40, which certifies R3 >= 0.9T there, about half of the exact values; the seventeenth
  has a real deep bottleneck (its exact R3 is only T + 2) and needs a window of 17 blocks, then
  also deficit 0 (Tables 2 and 3). Subsection 22.8 lists the approaches that fail, with the
  evidence (more memory, explicit Duplicator strategies, windows and floors, joint propagation,
  one consistent world, charging the line, structured bases, noise), and Subsection 22.9 what a
  proof still needs. The programs are `verification/exploration/deduction/rt4.c` and `rt5.c`;
  `deduction/NOTES.md` holds the research notes of all eighteen passes. The lower bound itself is
  open.
- **Fixed-distance bases, counting positions (Theorems 160, 164 and 167).** On the base in which
  every gate reads the gate H positions back, with H large, the relevance-pruned iteration
  finishes in O(log n) rounds at every noise level from 0.22 on. The earlier bound for this
  family started at 0.69. The level 0.22 is below 0.4468, up to which the smoothing of the worst
  base is as hard as P in BPNC; so at those noise levels the hardness belongs to particular
  bases and not to long pointers as such. The proof follows the open positions of two, then
  three, consecutive rows as a Markov chain and uses potentials checked in interval arithmetic
  (`rows_check.c`, `rows3_check.c`). Theorem 167 does this for any number of rows: lower noise
  levels then need only a computation. With four rows (`rows4_check.c`) the result holds from
  noise 0.22 on (Lemma 168).
- **Every noise level, given one estimate (Theorem 172).** The row method above cannot reach small
  noise: above an arbitrary input row the open count of the top rows can grow for a while. In an
  instance the input is never arbitrary, since every position is open at level 0. Theorem 172
  proves O(log n) rounds, uniformly in large H, at every noise level at which one explicit model,
  a tower in which every position starts open, keeps an open position at a single depth with
  small enough probability (Hypothesis H(eps); Lemma 171 shows that one depth suffices). The
  hypothesis holds in simulation at noise 0.2 and is stated for every noise level as
  Conjecture 181; with the short-pointer theorem it would give O(log^3 n) rounds for every
  fixed-distance base at every positive noise level (Corollary 173). The exploration behind it is
  in `verification/exploration/every_noise/`.
- **The estimate from noise 0.008 to 0.22 (Theorem 178).** The open tower is dominated by a
  one-dimensional cellular automaton read along its diagonals (Lemma 175). Weight functions on
  windows of 3 to 6 sites, in the style of Holroyd, Marcovici and Martin, decrease in every step
  of that automaton (Lemma 176). They are found by linear programming and checked in exact
  rational arithmetic (Lemma 177): on 183 boxes of noise levels and densities from noise 0.02 on
  (`diag_check.py`), and from 0.008 to 0.02 on 91 boxes with weights bilinear in the noise level
  and the density (`diag_pcheck.c`). The certificates are in `verification/scripts/diag_cover/`,
  and an automated referee rechecked the second part with an independent floating-point program
  (`diag_fcheck.c`). So fixed-distance bases with a large distance need O(log n) rounds from
  noise 0.008 on. Below 0.008 the hypothesis is still Conjecture 181: windows of 6 sites stop
  near 0.0077, and in simulation the automaton decays like a function of eps^2 s alone
  (Remark 180).
- **Dependent reads (Theorem 247).** A first proved bound for designs whose reads depend on each
  other (`scan_check.c`).
- **Greedy independent sets (Corollary 255).** The problem is the lexicographically first maximal
  independent set on a path with one extra edge per vertex. With a fraction of those edges
  random it stays as hard as the worst case up to 0.4468, is in NC for every such graph from
  0.7288 on, and the standard parallel greedy algorithm is slow on some of these graphs below
  0.3819.
- **What did not work** is recorded in `verification/exploration/README.md`: no base was found
  that defeats the table iteration above noise 0.455, but the worst families look like a squared
  logarithm; and the two-row argument fails for bases with two distances.

Not refereed by a human. The proofs were developed with the assistance of an AI system; the
paper's status paragraph and Section 23 say which steps rest on computations and which were read
by automated referees. Nothing here bears on P versus NC in the worst case.
