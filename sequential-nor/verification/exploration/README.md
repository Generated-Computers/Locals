# Explorations after Theorem 160 (not refereed, not part of any proof)

These are records of searches and exact computations in floating point that guided the work on
"all bases from noise 0.455". Nothing in the paper depends on them. Negative results are kept
so that they are not repeated.

## table_hunt/ — is there a base that defeats the table iteration above 0.455?

Conjecture tested: for every base and every noise level from 0.455 on, the table iteration with
reach C log2 n finishes in O(log n) rounds.

- No family with polynomial growth was found (fixed, mixed, random-window, multiplicative, block,
  barrier, hierarchical and hill-climbed periodic bases; noise 0.46, 0.50, 0.60; n up to 2^26).
- If no base pointer lies within the reach, the table does nothing: the rounds equal the pruned
  depth. So the question is the pruned iteration on bases whose pointers are all longer than
  about log n.
- The worst families at noise 0.46 are a base of period 4 with distances 160, 106, 318, 54 and
  the base with distance 49 * 2^v2(i). Their rounds fit (a log n)^2 to about 3%, a plain
  logarithm misses by 40 to 100%. The data cannot separate a logarithm with a large constant from
  a squared logarithm. So "O(log n) for every base from 0.455" may be false as stated; a
  polylogarithmic bound is the plausible target.
- There is no visible change of behaviour near 0.455: the growth slows smoothly from noise 0.36
  to 0.60.
- The sound set-valued variant can be much slower than the plain table iteration (distances 49
  and 50 alternating: 1375 against 153 rounds at n = 2^24, noise 0.46).
- The bundle layouts of the hardness proofs were not part of the hunt.

`hunt.c` is the simulator (usage in its header), `validate.py` compares it with the definitions on
small instances, `run_families.py`, `climb.py`, `climb2.py` drive the runs, `fits.py` fits the
growth; the `.txt` and `.tsv` files are the outputs.

## several_distances/ — two rows do not suffice for two distances

Base of period 2 with two distances that preserve the parity of the position: the upper row
reads two lower rows alternately. `per2.c` and `per2b.c` compute, with a fixed density d of ones
among resampled reads, the largest ratio

    E[open positions of the upper row] / E[open positions below]

over periodic input rows, for the exact chain with 64 states. At noise 0.46 and d = 0.4 the ratio
is 1.2 to 1.6 when only the positions that the upper row reads are counted, and 1.4 to 2.3 with
half weights on all positions of both lower rows; it is 1.12 at noise 0.60 and 0.73 at 0.70.
So the two-row argument of Theorem 160 cannot reach 0.455 for several distances. The reason: an
open run of a lower row is split between two upper rows, and seeds with gaps each start a run.

## more_rows/ — one distance, more rows: far below the hardness level

`per3.c` is the same computation for one distance with R rows above the input row (R = 2 is the
chain of Theorem 160). Largest ratio of the top row to the row below it, over all periodic inputs
of period 8 and hill climbing at period 24 to 30, with d = 0.338 (0.3345 from noise 0.30 down):

| noise | R = 2 | R = 3 | R = 4 |
|---|---|---|---|
| 0.455 | 0.948 | 0.801 | |
| 0.44 | 0.988 (one word) | 0.817 | |
| 0.42 | 1.029 (one word) | 0.838 | |
| 0.40 | | 0.857 | |
| 0.36 | | 0.896 | |
| 0.30 | | 0.946 | |
| 0.25 | | 0.984 | |
| 0.20 | | 1.019 | 0.966 |
| 0.10 | | 1.075 | 1.001 |

This led to Theorem 164 (three rows, proved from noise 0.30 on) and to Theorem 167 (any number of
rows, given the computation). With four rows the theorem holds from noise 0.22 on (Lemma 168).

### A weighted count (`more_rows/per3w.c`)

Counting an open one with weight beta and an open zero with weight 1, in both rows, changes the
two-row ratio. With beta = 1.5 (d = 0.336, all periodic inputs of period 9) the largest ratio is
0.890 at noise 0.455 (0.948 unweighted), 0.938 at 0.42, 0.966 at 0.40 and 1.019 at 0.36. So two
rows with this weight would reach about 0.39 instead of 0.44. For three rows the weight does not
help (beta = 1 is best at noise 0.30, 0.25 and 0.20). Not used in the paper.

## Why all bases are out of reach of these methods (a summary)

Between 0.455 and 0.7288 the loss of every chain count is one rule: a gate that follows a one and
reads a one stays open only if both are open. A chain count can use only one of the two. When the
two causes are independent the rule makes such gates negligible (this is what the mean-field
results for designs and for random block bases use); when they coincide the chains overlap and
positions do not multiply (this is what the row argument uses, and it needs aligned reads). A base
can mix the two at every scale. Bounds on information flow (strong data processing along paths)
lead to the same count as the chains. No argument we know handles the mixture.

### Small noise (ideal model and real instances)

`rows_ideal` (`scripts/rows_ideal.c`) with 200000 positions per row: the number of open positions
decreases from row to row by a factor of about 0.970 at noise 0.15, 0.986 at 0.10 and 0.996 at
0.05, so one minus the factor is roughly proportional to the square of the noise. That is the
rate of two consecutive resampled reads of a one (a regeneration in the proofs). On real instances
with H = 2000 (`rows_depths 0.10 2000 160 2 1` and the same at 0.05) the largest depth is about
the number of rows (83 and 162 for 80 and 160 rows), as expected while the number of rows is
below the inverse of that rate. Conjecture: for every noise level eps > 0 the relevance-pruned
iteration on fixed-distance bases with H >= H_0(eps) needs O(eps^-2 log n) rounds. Each row added
to the method of Theorem 167 lowers the level, but no fixed number of rows reaches every eps > 0;
that needs an argument that is not a computation.

## every_noise/ — one distance at every noise level: the mechanism, and why rows do not suffice

The outcome is in the paper as Subsection 15.6: the open tower (Definition 170), the one-scale
bootstrap (Lemma 171), and Theorem 172, which proves logarithmic depth for large distances at
every noise level at which Hypothesis H(eps) holds; the hypothesis itself is Conjecture 181, and Theorem 178 proves it for 0.008 <= eps <= 0.22. The
notes below are the exploration that led there.

All statements here are about the ideal model (rows of the fixed-distance base, resampled reads
replaced by fresh closed bits of density d) and are numerical, except where a short proof is
indicated.

**Open positions are a discrepancy.** Put y = x xor ((row + column) mod 2). Then a gate is an AND
of y on one colour class of the checkerboard and an OR on the other, and a fresh bit enters as a
forced value (probability d) or as the identity (probability 1 - d). So the ideal model is a
monotone system. The status rule f is three-valued (Kleene) logic for NOR, and for monotone gates
three-valued logic is exactly the sandwich: a position is open at the level of its row iff its y
differs between the two towers started from y = 1 and from y = 0 on the bottom row with the same
noise. `ypic.c` checks this cell by cell (no mismatch in 1000 rows of 200000 positions at noise
0.10). In the same way `couple.c`: two towers from different bottom rows and the same noise become
equal at rate 1.35% per row at noise 0.10, the rate at which the open positions decrease.

**Frozen rows and walls.** In the frame that moves one column per row, a gate reads its left
neighbour (new) and its right neighbour (old): x(r,c) = NOR(x(r,c-1), x(r-1,c+1)). Without noise
the fixed rows are exactly the maximal independent sets of the path (gaps 2 and 3 between ones),
and one row reaches one. In y these are domains of y = 0 and y = 1 of odd length at least 3; the
walls between them are the gaps of length 3. `walls.py` and `single.py` enumerate the effect of one
noisy gate exactly: every wall moves two columns right with probability eps (a resampled 0 at the
wall, or a resampled 1 just after it, which takes two rows) and two columns left with probability
eps d; all other single events heal within one row. A new domain of length 3 appears where two
consecutive gates are resampled (probability eps^2 d(1-d) at a gate of one parity). `dens2.c`: the
wall density in the long run is 1 - 2d, about 0.34 sqrt(eps) (0.105, 0.076, 0.048 at noise 0.10,
0.05, 0.02), so d tends to 1/2.

**Why the decay is of order eps^2.** All walls have the same law, so the length of an open run (a
discrepancy domain, bounded by walls of the two towers) changes with mean zero to first order: the
open mass is a martingale to first order, and it decreases through the second-order events. In
the true dynamics (`shortdom.c`, noise 0.05) isolated open runs of length 2, 4, 6 and 10 all decay
at about 1.4 eps^2 per row, the same rate as the bulk.

**Why no fixed number of rows reaches every noise level.** The method of Theorem 167 needs, above
an arbitrary input row, open count of row R at most theta times that of row R - 1. Two obstructions
(`advR.c` hill-climbs periodic input words; `rowsprof.c` prints the open density of each row):

- The density range of Lemma fddens tends to [1/3, 1/2] as eps -> 0. At d = 1/3 a closed gap of
  length 3 between open runs adds eps(1 - 2d) per row, more than the second-order decay. Four rows,
  eps = 0.02, d = 1/3, theta = 1 - 0.3 eps^2: the input word of runs of 5 open and 3 closed gives
  +4.6e-4 per step. Counting run ends with weight 1 in addition to open positions removes this
  (-1.8e-3).
- Input rows with long runs of zeros. Word (value,status) 00 10 00 10 00 01 00 00 00 at eps = 0.02,
  d = 1/3: open densities of rows 1..5 are 0.00374, 0.00442, 0.00442, 0.00442, 0.00443; for four
  rows the average of the potential's reward is positive even at theta = 1 (2.6e-6, and 2.2e-6
  with the run-end count). Above this fixed input the open count of the top rows still increases
  slowly, while in the true dynamics every open run decays.

**One copy at a time, and why no row-to-row potential exists** (`every_noise/lyapunov/`). Let S
be one sweep without noise. Every sweep output (any row of the model) satisfies: y goes up only at
odd columns and down only at even columns; one clean sweep turns it into a maximal independent set
(checked on 20000 random cases; the proof is a two-line case check). Count the discrepancy after
healing, M = ones(S(Y+)) - ones(S(Y-)). Since the two copies share the noise and Y- <= Y+, the
expected change of M in one row is exactly G(Y+) - G(Y-), where G(Y) = E[ones(S(N(Y)))] -
ones(S(Y)) concerns one copy only. So M shrinks by a factor 1 - k eps^2 in every configuration iff
G + k eps^2 ones(S(.)) is antitone. To first order, on clean rows, G(Y) = eps (1 - 2d) (number of
0-domains of length 3 - number of 1-domains of length 3), and G = 0 to first order when d = 1/2
(`mis1.py`: every comparable pair is tight at d = 1/2).

For d < 1/2 this cannot be repaired by a local potential:

- One copy, weights a(L) on domain lengths (`lp1b.py`): a 1-domain of length L in a sea of zeros
  must have a first-order drift f(L) that is nonincreasing in L, at most 0 at L = 3 (compare with
  the empty row) and, by the complement symmetry, at least 0; with bounded slopes f tends to 0, so
  f = 0, which forces a(L) linear, i.e. no correction at all. The LP confirms: smallest worst
  first-order violation 0.107 at d = 1/3, 0.031 at d = 0.45, 0 only at d = 1/2.
- Pairs, all patterns of width up to 4 over {both 0, both 1, discrepancy} (`pairlp.py`, rings of
  width 16): the worst first-order drift cannot be brought below 1/3 at d = 1/3. The binding pairs
  have a short 0-domain of Y+ next to a short 1-domain of Y-.
- Heuristic reason: without nucleation each copy coarsens (annihilating walls); a discrepancy
  boundary meets a dying short domain at rate about 1/t, and each such death adds about 1 - 2d.
  So the expected discrepancy can grow like (1 - 2d) log t until nucleation takes over at
  t ~ eps^-2. No functional of bounded range decreases from row to row; a proof has to be
  multi-scale, or has to show that d is within O(eps) of 1/2 (the measured 1 - 2d is about
  0.34 sqrt(eps), which is not enough).

**Multi-scale step 1: only the fully open start matters, and one scale suffices.**
(`every_noise/allopen.c`.) Encode the pair as one row of values in {0,1,2} (0: both towers 0,
1: they differ, 2: both 1). Then AND cells take the minimum and OR cells the maximum; a resampled
read enters as 0 or 2 at an AND cell (forced, neutral) and as 2 or 0 at an OR cell. The value 1
(an open position) is never produced by a resampled read, only copied.

- *No adversary.* With levels going down one per row and every position open at level 0, the
  open set of row r at level t is exactly the set of 1s of the tower started all 1 at row r - t
  (in the ideal model; far reads to open positions and the row seams come on top, as sources in
  the proofs above). So the input row of Theorem 167 is never arbitrary: it is always "all open
  t rows earlier". Put p_s = sup P(value 1 at depth s, start all 1), the sup over cells and over
  densities d in a box [d_a, d_b] chosen per read.
- *Bootstrap (proved).* p_{t+s} <= p_t * E[ 1{1 at depth s} |K_s| ], where K_s is the backward
  cone of the cell through all read edges and through left edges up to the nearest forced
  resampled read in each row; |K_s| = 1 + G_0 + ... + G_{s-1} with independent G_j geometric
  of parameter eps*d_a. Proof: the tower restarted all 1 at row t dominates (monotone), and a 1 at
  depth t+s is copied along dependency edges from a 1 at depth t inside K_s; the restarted tower
  and K_s use only rows after t, so they are independent of row t. Hence, if for one s
  m p_s + E[|K_s|; |K_s| > m] <= 1/2 for some m, then p_t <= 2^{2 - t/s} for all t (p_t does
  not increase in t, since restarting all 1 dominates). No per-row
  contraction and no potentials are needed: one number at one scale gives exponential decay.
- *Numerics.* Open fraction from the all-open start decays at 1.35 eps^2 per row for d = 0.40
  to 0.46 (0.95 eps^2 at d = 1/3, 1.48 eps^2 at d = 1/2), with open runs of mean length about
  2.1 eps^-1/2 throughout. The criterion (with m = 1.1 E|K_s|) holds at s = 200 for eps = 0.2
  (p = 6.0e-5, E|K| = 2301, product 0.15), at s = 800 for eps = 0.1 (p = 1.35e-5,
  E|K| = 16970, product 0.25) and, by extrapolating the clean exponential, at s about 4000 for
  eps = 0.05; roughly s_eps ~ 10 eps^-2.

What is left for a theorem at every eps > 0: (a) a proof that p_s <= c eps d / s at one scale
s (for instance any bound p_s <= C exp(-k eps^2 s) with explicit C, for every d in the density
range), and (b) the transfer of the bootstrap to real instances (sources, seams, densities that
drift by at most delta, as in Theorems 160-167; with the cone bound for each source). Part (b)
is routine work of the kind already done. Part (a) is the multi-scale core: the runs have length
eps^-1/2, their ends diffuse at rate eps, and they disappear on the time scale eps^-2; a proof has
to follow single runs in a typical background, where the first-order bias of short domains
(above) is of the same order as the decay.

**Multi-scale step 2: attacking the estimate (no proof).** Three equivalent forms of what is
needed, p_s <= c eps d / s at one scale (any bound p_s <= C s^(-1-a) with explicit C also
suffices, since the bootstrap upgrades it):

- *Tower:* the fully open tower in {0,1,2} keeps a 1 at depth s with probability p_s.
- *One copy:* by the complement-shift symmetry p_s = P(U(x)=1) + P(U(x+1)=1) - 1 for the single
  copy U started all 1; so p_s is the magnetisation that the all-1 phase still has after s rows.
- *Game:* AND cells are moves of a refuter, OR cells of a prover; each move goes left or down;
  a resampled 1 gives the mover an immediate win, a resampled 0 forbids the move down. p_s is the
  probability that neither player can force a win within s rows. A single resampled read never
  decides the game, since the opponent steps around it; a decision needs a double threat, two
  resampled reads at adjacent cells. That is where eps^2 comes from.

Routes tried and why they fail: counting draw paths (one constraint of size eps per cell against
exponentially many paths); regeneration blocks (a fully resampled segment long enough to survive
has probability exp(-c eps^-1/2 log 1/eps)); per-row potentials (the first-order bias of short
domains, above); balance of the stationary state alone (a symmetry-broken phase is not excluded by
the short-domain terms, since most droplets die at length 3).

What the relevant evolution looks like (`every_noise/onecopy2.c`, one copy started all 1): the wall
density settles within about 100 rows at eps = 0.1 (0.105) and 500 rows at 0.05 (0.075), while
the magnetisation decays at 1.35 eps^2 per row. Along this evolution the first-order bias
2 eps (1 - 2d)(n03 - n13) is only about 3% of the nucleation term 3 eps^2 d(1-d) mu (ratio 0.028
at eps = 0.1, 0.031 at 0.05), so the adversarial obstruction of the previous paragraphs does not
arise here. Nucleation accounts for 0.74 eps^2 of the 1.35 eps^2; the rest comes from other pairs
of noisy reads. So the estimate is a two-time-scale (hydrodynamic) statement: the wall gas
equilibrates fast, and the magnetisation is a slow variable that is a martingale to first order
and decays at second order. A proof needs a quantitative local-equilibrium argument for this
non-reversible one-dimensional interface gas; nothing of that kind is done here.

**Multi-scale step 3: a cleaner form, and the sub-lemmas a proof needs (no proof).**

- *A one-sided cellular automaton.* Read the ideal tower along anti-diagonals tau = row + column
  (row frame). In the checkerboard picture every site r of diagonal tau does the same thing:
  sigma_tau(r) = sigma_{tau-1}(r) AND xi at even tau, OR xi at odd tau, where xi is the left
  neighbour sigma_{tau-1}(r-1), resampled with probability eps (forced: 0 at AND, 1 at OR, with
  probability eps d; neutral otherwise). Site 0 is the bottom row, held at 1 in one copy and at 0
  in the other. So p_s is the influence of the boundary on site s in a stationary one-sided 1D
  probabilistic cellular automaton with alternating AND/OR updates (`every_noise/pca.c`
  reproduces the tower: 8.45e-2, 7.49e-3, 6.79e-4, 6.01e-5 at sites 50, 100, 150, 200 for
  eps = 0.2, against 8.44e-2, 7.53e-3, 7.30e-4, 5.95e-5). Each site records the parity of the last
  "decisive" input (a 0 at an AND step, a 1 at an OR step), so it copies its left neighbour's phase
  with a delay of one or two steps; a single resampled read changes one site for one step and
  heals; two adjacent ones flip a phase for good. This is the positive-rates territory for
  non-reversible one-sided automata, where no general theorem gives a rate.
- *What a proof needs.* (A) A clean-run lemma: an open run whose surroundings contain no other
  walls loses mass at rate at least c eps^2 (droplets born inside keep an expected size of
  5(1+d)/(2+d) >= 2.86 after their first move; merges of droplets and deaths of short open runs
  only remove open positions). (B) A local-structure lemma for the fully open evolution: the
  agreement region next to an open boundary rarely holds a short domain. Measured (`gaps.c`, one
  copy run for 30 eps^-2 rows): the fraction of walls next to a domain of length 3 is 0.67, 0.55,
  0.43 and 0.30 at eps = 0.2, 0.1, 0.05 and 0.02, about eps^0.38. These are almost all
  newborn droplets, whose density per cell is of order eps, so near a given boundary the bias is
  of order eps^2 (1 - 2d), small against nucleation in a run of length eps^-1/2, as measured
  (3%). (C) The bootstrap. (A) and (B) are local-equilibrium statements about a one-dimensional
  gas of walls with pair creation; neither is proved here.

So the next step is not more rows. A proof for every eps > 0 needs either a comparison over
about eps^-2 rows, proved by hand from the wall picture (the open mass is a first-order martingale
and a second-order supermartingale), or a one-step inequality for rows that the dynamics can
produce rather than for arbitrary input words; and the transfer of Theorem 167 has to be redone
for whichever of the two is proved.

## skipping_pointers/ — pointers that never decrease: where the row argument stops

Toward bases with nondecreasing pointers ("ordered" bases). Two cases beyond a fixed distance:

- **Repeated reads.** If k consecutive gates read the same position, an open one there opens
  about k(1 - eps) gates above it. No inequality between the open positions of consecutive rows
  can hold; weights that decrease along the pointers would be needed. Block bases are of this
  kind, and for them 4/9 is the exact level of the pruned iteration, so no theorem for ordered
  bases can go below 4/9.
- **Skipped positions, no repeats** (the distance g - j_g never increases). `skip.c` lets the top
  row skip positions of the row below; `skip3.c` does this at both levels of a three-row chain.
  The input row is unconstrained, because with skips two consecutive reads need not be adjacent.
  Largest ratio found by hill climbing (d = 0.338, periods 8 to 12, up to two skipped positions):
  two rows at noise 0.46: 1.33 to 1.51; three rows: 1.09 at noise 0.46, 0.995 at 0.48, 0.94 at
  0.50, 0.89 at 0.52, 0.81 at 0.55. So three rows could give a theorem for such bases from about
  0.52, not from 0.455. The worst inputs put the reads on one phase of an alternating row, which a
  real base cannot arrange; the relaxation to an arbitrary input row is what costs here.

## Other closed routes (from the work before Theorem 160)

- A fixed distribution of hard instances does not follow from the embeddings (Remark 257).
- For all bases: no choice of norm or weights improves the chain count (the row sums of the
  powers of the kernel are exact); conditioning only on long pointers gives a relevance of about
  0.889 against 0.9 per gate; fractional moments give the same recursion.
- For the potentials of Lemma 159: potentials that are nonnegative at every state, and a density
  that may vary over the whole interval [l_4, mu_4] inside one window, are too pessimistic; narrow
  boxes of the density around its value at the start of the window work.

## deduction/ — bounded-memory deduction on block bases

The programs behind the section "Bounded-memory deduction on block bases": exact values of the
existential 3-pebble game, route-depth potentials with the naive and the drop rule for held truths
(`rt4.c`), the route table of one lie and one cut with exact windows at the output and at the facts
(`rt5.c`), windowed potentials and their certificates, and the closed-form statistics (cut damage,
ladders, gaps excluded by hypothesis (W), floor rises). Unlike the folders above, the certificates in
that section are computed by these programs; see `deduction/README.md` for the commands.
`deduction/NOTES.md` holds the research notes of all eighteen passes over the lower bound, including
every approach that failed.
