<!-- Research notes behind Section 22 of the paper ("Bounded-memory deduction on block bases"), kept as written during
the eighteen passes over the problem (2026-12-03 to 2026-12-16). Section 22 is the summary; these notes have the
details, the dead ends and the numbers. Only rt4.c, rt5.c and the scripts runk.sh and runu.sh are kept in this folder;
the other programs named below (peb.c, pebk.c, psi.c, sw.c, lw.c, pot.c, pair.c, ufl*.c, rt.c, rt2.c, rt3.c, real.c,
cyc.c, ...) were scratch tools and are not kept. rt2.c and rt3.c are earlier stages of rt4.c; their modes are still in
rt4.c and rt5.c. Theorem and section numbers in the notes are those of the paper at the time of writing (the Section 22
results are Proposition 258, Conjecture 259, Lemmas 260-263, Theorem 264, Lemma 265, Definition 266). Output files
(*.txt) named in the notes are not kept; the numbers quoted are copied from them. -->

# Lower bounds for a class of algorithms: notes (2026-12-03)

## Why "bounded neighbourhood" is the wrong class
The paper's iterations move information along the whole line in one round (prefix computations).
If a round may do that with unbounded state, position n learns the whole prefix in one round, so no
lower bound is possible. If the line is not free, the class does not contain the paper's iterations.
A class with a lower bound must restrict what is known or computed, not where it comes from.

## The class: sound deduction
F_v = CNF of the instance with the output negated: y_0; for every gate k, y_k <-> NOR(y_{k-1}, y_{j_k});
y_n = 1 - x_n. Unsatisfiable. Search(F_v): given an assignment y (by queries), find a falsified clause.
- Resolution depth of F_v = depth of the best decision tree for Search(F_v) (Prover may remember everything).
- k-memory version = existential k-pebble game (Spoiler remembers at most k answers) = k-consistency rounds
  (Atserias-Dalmau for width; Berkholz for rounds).
Every errorless iteration of the paper is a deduction: a round with prefix computations is O(log n)
resolution depth.

## Proven: deduction depth <= D(n) (ceil(log2 n) + 2) + 2, with 3 remembered values
Lie at p: y_p != x_p. Prover keeps a lie token P (start: query y_n; if y_n = x_n the unit clause fails).
Take the anchor r* of P attaining the minimum in D(P) = 1 + min_r V_r(P).
- Query y_{r*}. If it lies (r* >= 1 is a reset, relevant or not, x_{j} = 1): the clause (not y_r or not y_j)
  forces y_j = 0, a lie at j = j_{r*}; query y_j: either the clause fails or the token moves to j, and
  D(j) <= V_{r*}(P) = D(P) - 1.
- If y_{r*} is true (or r* = 0, y_0 true by the unit clause): binary search on [r*, P] finds g in (r*, P]
  with y_{g-1} true and y_g a lie (ceil(log2 n) queries). NOT gate: clause on (g-1, g) fails. x_{g-1} = 1:
  (not y_g or not y_{g-1}) fails. x_{g-1} = 0: g is a relevant non-reset (no relevant reset after the
  anchor), so (y_g or y_{g-1} or y_{j_g}) forces a lie at j_g; query it: fail, or token to j_g with
  D(j_g) <= V_{r*}(P) = D(P) - 1.
D drops by 1 per move, D(i) >= 1 for i >= 1, D(0) = 0 and y_0 is true: at most D(n) moves.
At most 3 answers are needed at any time (token, anchor or g-1, probe).
Consequence: wherever the relevance-pruned iteration needs O(log n) rounds (every base above 0.7288,
block bases over zero gates above 4/9, fixed-distance bases from noise 0.008 on) deduction depth is O(log^2 n).

## Observed (exact computations, small n)
- dt.c (exact decision-tree depth, n <= 12): DT >= D on uniform random parents; DT < D happens with short
  pointers (binary search along the line beats one hop per round).
- peb.c (exact 3-pebble game, block bases m = 8 over 8 zero gates, T = 8..48 blocks, n <= 400), R3 vs D:
  eps 0.05: T=8: 13 12 14 (D 9); T=16: 18 24 9 (D 17); T=32: 37 53 54 (D 33); T=48: 22 73 71 (D 48-49)
  eps 0.20: T=32: 28 24 19 (D 28-33); T=48: 41 21 31 (D 22-46)
  eps 0.50: T=48: 13 19 12 (D 10-27); eps 0.65-0.80: R3 10-15, flat in T.
  So with 3 remembered values deduction depth grows linearly in T where D does (below ~0.35; for these
  bases the pruned threshold is d* = 0.382) and stays flat above.
- Unbounded memory can be much stronger: e.g. two-sided constraints let the Prover search for a minimal
  element of an up-set; for an AND-pyramid with true inputs this takes O(log h), while the one-sided
  pebbling formula needs Theta(h) (Raz-McKenzie). So known pebbling lower bounds do not transfer directly.

## Open (the actual lower bound)
Conjecture: on smoothed random block bases (over zero gates) below the pruned threshold, every
k-memory deduction (fixed k) needs Omega(n / log n) rounds w.h.p. Route: a Duplicator strategy built on
the branching process of the paper's proof of Theorem thm:block / thm:blockzero (sets S_t), rerouting
the lie path when Spoiler pebbles it; Spoiler with k pebbles cannot block a supercritical branching.

# Second pass: attempt at the proof (2026-12-03)

Output position: for block bases take n = last position of block T (as in peb.c). If n is a zero gate,
y_n = 1 - x_n is refuted in two steps (query y_0), so F_v must be about a deep position.

## Lie form of the clauses
l_p = [y_p != x_p]. Gate g, inputs a = g-1, b = J_g:
  OR (x_a = x_b = 0):  l_g = l_a or l_b        F (x_a = 0, x_b = 1): l_g = l_b and not l_a
  I  (x_a = 1, x_b = 0): l_g = l_a and not l_b   A (x_a = x_b = 1):   l_g = l_a and l_b
  NOT: l_g = l_a.   Units: not l_0, l_n.
With both inputs truthful every gate is truthful. A single flipped input passes through OR (either
input), F (pointer), I (line), NOT; never through A. So the single-flip ("sensitive") predecessors of i
along its run are J_k for the OR gates k in (rho(i), i] and J_rho if the last reset rho(i) is an F gate:
exactly the "universal" alternatives (available whatever anchor Spoiler picks) that the paper's proof of
thm:block(b) uses (events E^D_l: OR gate, pointer in S', no reset in (k, i]).

## 1. Memory must stay below the block width (proved; unsmoothed block bases)
Proposition. On every block base with eps = 0 (every gate of block t >= 1 reads block t-1, all other
gates are zero gates, n = last position of block T), deduction that remembers 2m+1 values refutes F_v in
at most 1 + m(ceil(log2 T) + 1) + ceil(log2 m) steps, i.e. O(log^2 n) for m = C ln n.
Proof (Spoiler). Query y_n (a lie). Query all of block 0 (zero gates): a lie at a zero gate i is refuted by
querying y_0 (clause not y_i or not y_0). Keep: a lie w in block t_hi and the whole block t_lo, all
truthful. Query block t_mid position by position; if a lie appears, it becomes w and t_hi := t_mid,
otherwise t_lo := t_mid (drop the old block). Memory: 1 + m + m. When t_hi = t_lo + 1, binary-search the
line between the last position of block t_lo (truthful) and w: this ends with g-1 truthful and g lying,
and J_g lies in block t_lo, so all three variables of gate g are held and, both inputs being truthful,
a clause of gate g is falsified.
Meanwhile the relevance-pruned iteration needs about T = n/m rounds on these bases (numerically D(n) ~ T at
eps = 0; the proof of thm:block(b) should go through at eps = 0, to be checked). So the conjecture can
only hold for memory k well below m: it is a width-depth trade-off, not a statement about all deduction.
With smoothing (eps > 0) this strategy fails: resampled pointers cross every level, so no block
separates the instance, and Duplicator can hop just below a clean block through the highest of the
~eps*m resampled pointers of a run. Whether wide memory helps at eps > 0 is open.

## 2. Exact games (k = 3), more data
- peb2/peb3 (per-position values, m = 8, T = 24 and m = 16, T = 12, eps = 0.2): the value W(lie at P)
  of the state "lie at P" is about 1.2-1.9 times D(P) and grows linearly with the level of P; the
  exceptions are positions near the top whose lie contradicts the required lie at n directly (e.g. P
  read by gate n through a binary clause). Spoiler's optimal first probe from "lie at P" is within 3
  levels below P for most P; for a few P only deeper probes are optimal (up to 20 levels).
- peb16_sweep.txt (m = 16 over 8 zero gates, seeds 1-3), R3 vs D:
    eps 0.10: T=6 R3 10-15 (D 7-8); T=12 19-30 (13-14); T=18 18-30 (19-20); T=24 36-49 (25-26)
    eps 0.25: T=24 R3 19-36 (D 17-25);   eps 0.70: R3 12-15 for T = 12, 18, 24 (flat)
  So below the threshold R3 grows linearly in T, at about 1.5-2 times D; above it R3 is flat.

## 3. The Duplicator strategy (one explanation path, rerouted)
Potential: Phi = level of the lowest pebbled lie. Duplicator keeps one explanation path from the
pebbled lies down to the bottom level through universal edges (core nodes), with the run between the
OR gate and the node above it lying, and answers every other variable truthfully unless a clause among
the pebbles forces the value. A truth pebble q forbids a small set F(q) (q, its inputs, and the
positions whose lie would force a lie at q along hard implications); a probe that hits the free part of
the path makes Duplicator reroute below the lowest pebbled lie, or, if every Z-avoiding path meets the
probe, answer "lie" there (a cut), which lowers Phi by the depth of the cut.

Lemma (blocking sets; proved, purely combinatorial). Let G be a DAG with levels, edges going down
1 or 2 levels, "bottom" = the lowest level, "core" = nodes with a path to the bottom. Say B blocks u if
every path from u to the bottom meets B. Assume (P_{b,H}): for every core u and every B with |B| <= b
that blocks u, some element of B lies within H levels below u. Let Z not block w and Z u Y block w, with
|Z u Y| <= b, let pi be a Z-avoiding path from w and c its first node in Y. Then
lambda(w) - lambda(c) <= b(H+2).
Proof. Every node pi_j above c is (Z u Y)-blocked: otherwise pi up to pi_j followed by a (Z u Y)-avoiding
path from pi_j would avoid Z u Y (the prefix misses Y since c is the first Y-node). These pi_j are core
(pi reaches the bottom), so by (P), applied to the elements of Z u Y at or below pi_j, Z u Y has an
element at a level in [lambda(pi_j) - H, lambda(pi_j)]. An element at level e serves only the pi_j with
level in [e, e+H], an interval of H+1 levels. The levels of the pi_j above c run from lambda(w) down to at
most lambda(c)+2 in steps of 1 or 2, so the at most b intervals cover them with holes of at most one
level: lambda(w) - (lambda(c)+2) <= b(H+1) + (b-1) - 1, hence lambda(w) - lambda(c) <= b(H+2).
Consequence (if the strategy is consistent): Phi drops by at most b(H+2) per round, so
R_k >= (T - t_0) / (b(H+2)), with b = O(k * max |F(q)|).

Numerics for the hypotheses (core.c; m = 100, T = 100, and m = 300, T = 60; 200 samples):
- Core through universal block edges: mean number of such edges per position 1.48 (eps 0.1), 1.28
  (0.2), 1.13 (0.3), 1.05 (0.35); the core survives with density 0.4-0.7 up to eps 0.3 at m = 100 and
  dies at 0.35 (near d* = 0.382, finite-m fluctuations). D(n) stays ~T up to 0.35: D also uses anchor
  routes, which this core ignores. With m = 20 the core dies already at eps 0.1.
- H_b (least H in (P) for one node, via vertex max-flow): eps 0.1, m = 100: H_3 median ~7, max 19;
  eps 0.2, m = 100: H_3 up to 59 (of 100 levels); eps 0.2, m = 300: H_3 median ~6, max 25. So H
  shrinks as m grows; at m = C ln n one expects H = O(log n) by a branching-process estimate.
- Hard backward cones F(q) (chains of forced implications, soft steps counted only when the blocker
  is not core): mean size 5 (eps 0.1) to 13 (eps 0.2), heavy tail (>= 63 for 5% at eps 0.2), and they
  can reach far down through resampled pointers.

## 4. What is missing (the main gap)
(a) Consistency of the strategy with two-sided clauses. A lie also forces lies upward (OR readers, F
    readers with a truthful line input, I successors with a truthful pointer). The forward closure of a
    single lie is supercritical (mean number of sensitive inputs per gate ~1.24 at eps 0.1), so the
    honest propagation of one deep lie covers a positive fraction of every higher block. A lazy
    assignment (lies only on the path) is then detectable: Spoiler holds a lie c and a truth q in the
    hard forward cone of c and binary-searches the chain. Duplicator can escape at every soft step whose
    blocker is a core position (by declaring the blocker a lie, which needs its own path), so the
    forbidden set is the hard cone above, not the whole forward cone; but the bookkeeping for the extra
    paths, and the interference between paths (an I gate in a window whose pointer reads a lie breaks
    the window), is not done.
(b) The exact alternative, one defect and its full propagation (consistent everywhere except at the
    defect), avoids (a) but needs control of Flip(g) under cancellations (two flips meeting at an F or
    I gate cancel), i.e. of chaotic forward propagation; no tool for that here.
(c) The probabilistic hypotheses: core survival (paper's S_t argument), (P_{b,H}) with H = O(log n),
    and max |F(q)| = O(log n) w.h.p. With all three and (a), R_k = Omega(n / (k log^3 n));
    amortizing the cut depths (typical H is O(1)) should give Omega(n / log n).

# Third pass (2026-12-03, "keep working on the lower bound")

## 1. More memory changes the picture: exact games with 4 remembered values
pebk.c solves the existential k-pebble game exactly for k = 3, 4 (states of at most k-1 pebbles; k = 3
agrees with peb.c). Block bases over 4 zero gates, eps = 0.1 (k34_*.txt), R3 / R4 / D:
  blocks of 8:  T=2: 5-7 / 4-5 / 3-4;  T=6: 10-13 / 6-7 / 7-8;  T=10: 12-22 / 7-8 / 11-12
  blocks of 12: T=6: 13-14 / 7 / 8;  T=8: 16-18 / 7-8 / 10;  T=10: 15-23 / 7-8 / 12;  T=12: 16-20 / 8 / 14
  fixed T=8, m = 4, 6, 8, 10, 12: R4 = 6, 6-7, 7-8, 6-8, 6-8 (R3 = 7-12, 9-13, 10-19, 9-17, 6-18)
So with 4 values the game is nearly flat in T at these sizes, while with 3 values it grows linearly.
Principal variations (PV=1 ./pebk_pv ...) show why: Spoiler keeps y_0 = 1 as a permanent "context"
value and probes a position about halfway down; Duplicator has to say "lie" there, because the deep
explanations of the output all pass through one or two positions per level (the core is a handful of
positions wide at m <= 12), and a truth at such a cut, together with the context value, is refuted fast.
Each probe halves the remaining depth. With 3 values the same trick fails: walking down from a lie already
uses all three slots (the lie, the anchor, the probe), so a remembered truth below cannot be carried along.
Consequences: (a) the conjecture "Omega(n/log n) for every fixed k" is false at moderate block width; it can
only hold when m is large enough that the deep explanation structure has no narrow cuts (the bottleneck
depth H_b of core.c is ~6-7 levels at m = 100-300, far below T, so this is plausible for m = C ln n with C
large, but it is untested: exact k = 4 games stop at n ~ 200). (b) k = 3 is special and is the natural first
target: width-2 resolution depth = R3 (Atserias-Dalmau), and the relevance-pruned iteration is itself a
3-memory deduction (with a log n overhead), so a lower bound for k = 3 says that iteration is optimal up to
log n among such deductions.

## 2. The k = 3 game, empirically
- With 3 values, a truth pebble far below a lie never hurts Duplicator: pebq.c, fraction of pairs (lie P,
  truth q, q h levels below P) whose value drops by more than 1 below W(lie P):
    m=16, T=12: h=0 16%, 1 8%, 2 1.2%, 3 0.3%, 4 0.7%, 5 0.5%, h>=6: 0
    m=8,  T=24: h=0 23%, 1 17%, 2 6.7%, 3 2.3%, 4 1%, 5 0.1%, 6-9: 0, 10-15: <=0.5% (drops <= 7), >=16: 0
- Optimal 3-pebble Spoiler often works upward: it collects truths from the bottom (Duplicator answers
  truthfully) and only probes the output at the end, i.e. it re-runs the relevance-pruned iteration with two
  remembered values. So the game is two-sided: lies are refuted downward, truths certify upward.
- R3 vs D on other bases (genbase.py, n = 70): uniform parents R3 ~ D; short pointers R3 = 3 with D up to 7;
  "mixed" bases R3 = 5 with D = 17. There the output's lie is refuted by a local two-sided contradiction in
  6 gates (an A gate reading a position whose lie is forced), which D does not see. So no deterministic
  "R3 >= D/c for every base"; the statement has to be about random block bases.
- R3 at m = 12: T = 10: 15-23, T = 20: 26-32, T = 30: 32-49 (D = 12, 22, 33).

## 3. Candidate potentials for k = 3 (psi.c, compared with exact values via CMP=1)
- Core-path potential (universal edges, unit propagation of radius 1, the output always a lie):
  Psi <= 2W+3 on all states of two instances (m = 16, T = 8), but one-step drops up to T.
- Constrained pruned depth (forbidden positions = truth anchors of depth 0): same picture. The large
  drops come from a global cut near the bottom (positions 37/38 of block 1 in that instance): with that
  position pebbled truthful the constrained D collapses, although the real game value does not, because
  Spoiler cannot keep that pebble while walking down. Localizing the constraints to pebbles within H levels
  of each lie removes most of these, but then Psi overestimates states with two truths that certify the
  output's inputs from below (bottom-up certification, W <= 2, Psi = 8).
So a working potential must be two-sided (top-down depth of the lies and bottom-up distance of the truths
to the output) and must charge for the pebbles a strategy has to hold. Not found yet.
- Certification potential (MODE=2 BINUNB=1 RAD=1): truths count as free starting points of the pruned
  iteration (depth 0), not as forbidden lies; binary implications propagate without limit (Spoiler can
  binary-search chains of 2-clauses with 3 pebbles), ternary ones one step from a pebble; Psi = min over the
  lies (with the output always a lie) of the pruned depth D^Q. On three instances (m = 16, T = 8):
  Psi <= 2W + 3 on every state, and the worst one-step drop is <= 1 for 75-90% of states, <= 3 for 95-98%,
  with a tail up to 7-9. The tail comes from states that are already nearly contradictory through two
  binary chains meeting at one position (e.g. a lie forcing a lie at 37 and a truth forcing a truth at 37),
  where Psi overestimates W (W ~ 2-3, Psi 8): so Psi is a lower-bound proxy (W >= (Psi-3)/2 on these
  instances) but not yet a potential with bounded one-step drop. Next: close such pairs with one more
  Bellman step, or charge for chains that meet.

## 4. Where this leaves the proof
- Target theorem (k = 3): on random block bases below the pruned threshold, width-2 resolution refutations of
  F_v need depth Omega(T) (equivalently the existential 3-pebble game lasts Omega(T) rounds). Evidence: exact
  R3 grows linearly at every block width tried (m = 8 to 16), deep truth pebbles never matter, and the
  certification potential above already satisfies W >= (Psi - 3)/2 on the instances checked.
- For k >= 4 the analogous statement is false at moderate width (R4 flat in T at m = 12) and can only hold
  for m large; its proof would need control of narrow cuts, which the k = 3 case does not.
- The remaining step for k = 3 is a potential with bounded one-step drop that is defined from the instance
  (two-sided: top-down depth of lies, bottom-up certification from truths, binary chains contracted), and
  then a proof that random block bases satisfy the local properties it uses.
- Two look-ahead steps (BELL=2: Psi := min(Psi, 1 + min_w max_b min_kept Psi), twice) on the certification
  potential, m = 16 over 8 zero gates, eps 0.1, three seeds each:
    T = 8:  worst one-step drop <= 3 except one state (5); Psi(n) = 7-9, exact R3 = 12-13
    T = 12: >= 95% of states drop <= 2; tail up to 6-8 on <= 0.02% of states; Psi(n) = 13-14
    T = 16: >= 88% drop <= 1, tail up to 9-10 on ~1-2%; Psi(n) = 17-18; exact R3 = 30 on seed 3, and
            Psi <= 2W + 3 on all but 8 of 140364 states
    T = 20: >= 96% drop <= 1, tail up to 8-11 on < 1%; Psi(n) = 17-22
  So Psi tracks the exact value within a factor of about 2 (W >= (Psi - 3)/2 almost everywhere), but its
  one-step drop is not bounded: the tail grows with T. It is a good proxy, not yet a proof potential.

# Fourth pass (2026-12-04): k = 3, looking for an explicit Duplicator strategy
Method: fix a positional Duplicator strategy (answer as a function of the two held pebbles and the probe),
then compute Spoiler's best play against it exactly (psi.c, STRAT=1/2, SPV=1 prints the winning line);
sd.c does the same for single-defect assignments. Instances: m = 16 over 8 zero gates, eps 0.1; the exact
optimum R3 is 12-13 at T = 8, 19-30 at T = 12-16.
- Greedy on the certification potential (BELL=2): lasts 6-8 probes at T = 8, 7-12 at T = 12-16 (optimum
  19-30). Spoiler wins by certifying the output upward: the strategy answers "truth" at positions close to
  the output whose depth D is large (e.g. 135 with D = 8, 144 with D = 9), and two such truths certify an OR
  gate, then the output's line input. Free truths at deep positions are gifts.
- Single-defect assignments (sd.c: y = trace with one gate faulty, recomputed above): only 9-17 of 152 gates
  change the output when faulted (flips die at A gates and cancel at F and I gates), and this restricted
  Duplicator lasts 5-7 probes (optimum 12-13). The real adversary needs many simultaneous faults: the
  min/max tree of D (both inputs of an A gate must lie).
- Local depth threshold ("near a held lie, answer lie iff D(w) >= D(u) - delta"): 3-4 probes. Lying at all
  deep nearby positions creates F/I gates with both inputs lying, which Spoiler finds at once.
- Greedy on the constrained depth: 5-6 probes. The winning line exposes a two-sided effect that D ignores:
  gates 147 (OR, reads 134) and 148 (I, reads 134) lie in the same run, so a lie at 134 makes 148 truthful
  and breaks the run; explaining the output through 134 is impossible. Adding this "window interference"
  to the constrained depth did not change the values on these instances.
- Where the optimal Duplicator must answer "lie" from a single held lie at u (pebL.c, T = 12, W >= 4):
  probes in u's run 39-44%, at anchor pointers 34-37%, at OR-gate pointers of the run ~10%, at the line
  at or below rho'(u) 16-20%, other positions within 2 levels below 5-7%, 3-5 levels below 0.3-0.7%,
  6+ levels below 0-0.2%, above u 3.5-10% (forward consequences). The optimal strategy is local, but its
  local decisions are not captured by any of the simple rules above.
Next idea: a sliding-window adversary. Answer by optimal play in the exact 3-pebble game restricted to the
few levels around the held pebbles (lower boundary free), truth outside. If it survives ~cT probes against
the best Spoiler, the proof splits into (i) consistency across window boundaries and (ii) the window game
gaining a constant per level, a statement about i.i.d. random windows.

# Fifth pass (2026-12-05): sliding-window adversaries for k = 3 (sw.c)
Method as in the fourth pass: a positional Duplicator built from window games, then Spoiler's exact best
reply (value iteration, free drops). Levels: zero gates are level -1, block t is level t. Duplicator's answer
to probe p with held S: anchors = p and S; window = levels [min anchor level - H, top] (one-sided) or
[min - H, max + HUP] (two-sided); answer the value that maximizes the exact 3-pebble value of the window game
(ties to truth). Full window (H large) reproduces R3 exactly (sanity check). Instances m = 12 over 4 zero gates
unless said otherwise, eps 0.1. "a/b" = probes Spoiler needs against the window Duplicator / exact R3.
1. Truth below the window (variables below fixed to their true values), one-sided:
   T = 8: H 2: 7/18, 5/16; H 3: 18/18, 8/16; H 4: 18/18, 9/16.  T = 12: H 4: 6/20, 6/16; seed 1 needs H 6-8
   (19/20, 20/20). The needed depth grows: a lie near the top needs a deep explanation, and truncating it makes
   the lie look as bad as the truth (seed 1, T = 12: gate 142 reads 104 three levels down; seed 2, T = 8: a
   truth at 94 forces the output's explanation through a noise edge into gate 7 at level 0).
2. Free bottom (variables below free): useless. Almost every window state is a forever-win for Duplicator,
   so the depth information is lost (R 4-11 vs 16-20). The "explanation depth" Duplicator (answer to maximize
   lowest-lie level minus the lowest free-bottom window where Duplicator still wins) lasts 3-11.
3. Free bottom with terminal values (MODE 2): Spoiler may cash in a held lie at a variable v below the window
   for term(v) probes.
   - term(v) = exact single-lie value W({v lie}) from the full game, one-sided: H 1: 17/18, 11/16 (T 8);
     H 2: 18/18, 15/16 (T 8), 19/20, 16/16 (T 12), 25/26, 22/25 (T 14), 32/32 (T 20 seed 1);
     H 3: 26/26, 23/25 (T 14).  So the optimal Duplicator is local downward given single-lie values.
   - term(v) = c D(v), c = 1.5 (results nearly the same for c = 1, 2, 3), one-sided, H 2:
     T 8: 17/18, 14/16; T 12: 19/20, 16/16 (H 1: 19/20, 14/16; H 0: 17/20, 9/16); T 14: 24/26, 21/25;
     T 20: 14/32 (H 3: 31/32), 22/26; T 30: 46/49, 27/32; m = 16 over 8, T 8: 12/13, 11/12, 13/13 (H 2).
4. Two-sided windows (top free, output's unit clause only when inside), c D below, H 2:
   m = 12, T 10: HUP 0: 11/23, 5/15; HUP 1-3: 22/23, 14/15. But m = 16, T 8: 7/13, 5/12, 2/13: the output
   reads gate 98 (noise edge from level 8 to 5), and a truth at 98 forces the output truthful; a free top
   cannot see it. Top terminal values (cash in c_U * D of the output with held truths pinned) help a little
   (7-12 of 12-13 at c_U 2-3) but hurt elsewhere; also propagating held lies forward (cancellations at F and
   I gates) makes it worse (4-8): the pinned D assumes Spoiler holds the pin for the whole refutation, which
   costs a pebble, so it is too pessimistic for pins far from where the refutation happens.
5. Exact single-lie values against D (T 14): mean about 1.6-1.8 D up to D 10, then saturating at R3
   (a single lie can always be ignored). Minimum mostly >= 1.5 D - 1, but outliers (seed 2: D 15 refuted in
   10, D 11 in 13): lies near the top whose forward consequences make the output truthful.
Reading: the optimal Duplicator is local downward. Its decisions need only 2-3 levels below the lowest held
pebble, plus D of single lies below. Upward it is not local: long-range edges into the output region matter,
and the window must reach the output. A proof along these lines would be an induction downward with a
2-3 level window lemma ("a committed lie at v survives c D(v) - c0 probes"), plus a global argument for the
region between the pebbles and the output (the certification attack), which is where it gets hard.
6. Fixed depth H = 3, c D below (c = 1.5), one-sided, seeds 1-3 (a/b = window Duplicator / exact R3):
   m 12: T 8: 18/18, 15/16, 6/6; T 12: 19/20, 16/16, 16/19; T 16: 22/23, 26/27, 18/20;
         T 20: 31/32, 23/26, 30/32; T 30: 45/49, 29/32 (seeds 1-2).
   m 16 over 8, T 10, seeds 1-4: 20/21, 18/18, 15/18, 17/18.
   Worst ratio 0.83, no trend in T: one fixed window depth suffices on all these instances.

# Sixth pass (2026-12-05, "Try the lemma"): the downward window lemma (lw.c). NOT proved; FALSE as stated.
Tool lw.c: for every position v, the downward window game G_H(v) = exact 3-pebble game on the clauses of the gates
g <= v with level in [lev(v) - H, lev(v)], unit "v lies", variables below free, and a held lie u below the window
cashes in tau(u). B(v) = value of the state {v lies}. TAU 0: tau = round(CD*D - C0) (the lemma "B >= tau" checked
pointwise); TAU 1: tau* = bottom-up fixpoint; H 1000 gives the exact value of the downward formula F_v (gates <= v,
y_0 = 1, v lies), which is the real formula when v = n. EXSTEP compares with exact; EXPL adds the explanation
recursion below; DUMPJ=v prints the base up to v (feed to sw with JIN=1 H=100 PV=1 for the exact optimal line).
1. The lemma in its D form is false pointwise. m 12 over 4, T 12, seed 2: v 124 (D 11) and v 134 (D 12) are refuted
   in 6 probes in their own downward formula. "B(v) >= c D(v) - c0" fails at 8-60 of 160 positions for every
   c in {1, 1.2, 1.5}, c0 in {0, 2, 4}, worst deficit 4-11. Mechanism at 134: 134 is an F gate, so its lie forces a
   lie at its pointer 119 (an OR gate); a lie at 119 forces, through the I gate 120 (line 119, noise pointer 33 at
   level 2), a lie at 120 unless 33 lies; a lie at 120 forces lies at its OR readers 121 and 132, hence at the
   A gate 133 (line 132, pointer 121), and a lie at 133 makes 134 truthful. So the lie at 134 costs either the cheap
   lie at 33 (D 4) or a short contradiction. D sees none of it: forward consequences of a forced lie inside the
   same two levels, plus one noise edge.
2. The bottom-up window recursion tau*_H tracks the exact downward value at T 12 (H 2: within +-2 at 156 of 160
   positions, one +6) but not at T 20: H 2 errors -9..+8 (seed 1, v 186 is +8; needs H >= 3), H 3 errors
   -10..+5 (seed 3, v 232 +5), and tau*(n) = 25, 21 against exact 31, 31. So it is neither a sound lower bound
   (overestimates up to +5 at H 3) nor tight, and its loss grows with T.
3. Explanation recursion E_H (rigorous lower bound for the WINDOW games, not for the real game): E_H(v) = 1 + max over
   boundary flip sets F that flip v in the window circuit (levels [L-H, L], gates <= v) of min_{u in F} E_H(u);
   bottom windows take the exact value. A fixed satisfying assignment of the window is a Duplicator strategy there,
   so E_H <= tau*_H (checked: 0 violations). E_0 is about D - 1 and fails like D (E_0(134) = 11, exact 6).
   E_1 is far below the exact value (E_1(n) = 4-9 where exact is 12-20) and stayed below it at every checked
   position (about 380, five instances) except one: m 16 over 8, T 8, seed 2, v 144: E_1 = 7, tau*_1 = 11,
   exact 5. There 144 (F gate) forces a lie at 132 (OR: lie at 131 or 111); a lie at 131 (F gate, pointer 112)
   needs a lie at 112, and a lie at 111 forces a lie at its line reader 112 (x_112 = 1). So 112, two levels down,
   is a cut of size 1, created by a forward consequence; and the lie at 112 is much cheaper in the context of 144
   (gates 113..144 present) than in its own downward formula.
4. Reading. The value of a lie at u depends on the gates ABOVE u (its forward consequences up to the top) and on
   the other held pebble, not only on what lies below u. Every purely downward induction (D, E_0, E_1, tau*_H) is
   off at some positions, by up to a factor 2. So the split "downward window lemma + separate upward argument" does
   not exist: the lemma itself must carry the context above the lowest lie, which is exactly what the one-sided
   window of sw.c (lowest pebble - H up to the output) does, and why it works.
5. Useful exact reformulation (y-values, not lies): the clauses of F_v say that {g : y_g = 1} is a KERNEL of the
   gate DAG: independent (binary clauses not(y_g and y_a), not(y_g and y_b)) and absorbing (ternary y_g or y_a or
   y_b), with y_0 = 1 and y_v != x_v (x = the unique kernel). Binary implications: y = 1 forces 0 on every
   neighbour (inputs and readers), y = 0 forces nothing (NOT gates aside). With two held pebbles the only forced
   answers are: a neighbour of a held 1 is 0; the third member of a gate triple (g, g-1, J_g) with the other two
   held at 0 is 1. Every Spoiler win ends inside one closed gate neighbourhood. A context pebble can be carried
   down only through forced moves (each forced move keeps it, any free choice costs a slot): this is the precise
   sense in which k = 3 is special.
What a proof would need now: an induction over a state = (lowest held lie, its context above), e.g. a potential
defined by the one-sided window game of sw.c with terminal values below, and a one-step inequality for it; or a
Duplicator that picks a global assignment with defects at the bottom (circuit evaluation, consistent everywhere
else) consistent with the two held pebbles, with progress measured by cuts (the blocking-set lemma of the second
pass with b = 2), which needs robustness of explanations against two pinned values (narrow cuts like 112 above
must be rare and shallow).

# Seventh pass (2026-12-07, "Test the potential"): window values as a potential (pot.c). Not a proof; a certificate
Tool pot.c (same instances, levels and clauses as sw.c). State S = at most 2 held pebbles consistent with the real
clauses; L(S) = lowest held level (T if none). Window game G_lo: clauses of the gates at levels >= lo PLUS the unit
clause y_0 = 1 (without it every window above level 0 is off by one), variables below lo free, a held lie u below lo
caps the value at tau(u). Potential Phi(S) = min over depths h in [HMIN, H] of the value (W semantics, 0 = next probe
wins) of S in G_{L(S)-h}, then min over the subsets of S (free drops). Cash-in values tau:
  TERM2 0: exact single-lie values W({u lies}) of the full game (circular; a test of the window structure only);
  TERM2 2: upward recursion tau(u) = min_h value of {u lies} in G_{lev(u)-h}, minus TC; built level by level, the full
           game only for the bottom levels (lev <= HMIN - 1). Uses no exact value above the bottom.
Check, over ALL (S, probe p): deficit = Phi(S) - max_b cval(S,p,b), cval = 0 if S + (p,b) falsifies a real clause, else
1 + min Phi over the kept 2-subsets. Lemma (trivial): if every deficit is <= d, Spoiler cannot win while Phi > d and
each probe lowers Phi by at most d + 1, so R3 >= (Phi(empty) - d)/(d + 1) + 1 (d = 0: Phi(empty) + 1 <= R3).
With exact tau every window value is >= the exact value (a cash-in is an upper bound); checked, never below.
Instances m 12 over 4 zero gates, eps 0.1, seeds 1-3 unless said otherwise. "max d" = largest deficit, "a/b" = Phi(empty)+1 / R3.
1. Exact tau, one fixed depth H (HMIN = H):
   H 1: max d up to 8 (T 8), 7 (T 12).  H 2: up to 4 (T 8), 5 (T 12).
   H 3: T 8 and m 16 over 8, T 8: max d 1 everywhere; T 12: 1, 3 (seed 2), 1; T 16: 1, 4 (seed 2), 2; T 20: 2, 4.  H 4: like H 3.
   Window values are NOT monotone in the depth. T 16 seed 2, {137 lies} (level 11), exact 15: depths 1-4 give 21, 18, 19,
   15. The exact refutation descends 137 -> 134/135 -> 124/123/122 -> 109..105, using truths at 98, 99 (level 7) whose
   own clauses lie just below a depth-3 window, and only then jumps from 105 through a noise edge to 9 (level 0, cheap).
   A held truth below the window is free in G_lo, so a window that stops above level 7 cannot see that the chain is
   forced. T 12 seed 2, empty state: windows lo <= 7: 15 (exact), lo 8, 9: 18, lo 10, 11: 16, lo 12: 17.
2. Persistent deficits of 1 at every depth ("connection cost"). Spoiler's exact line often works on deep truths with
   both pebbles and touches the top only at the end; the window game must hold the boundary lie as a pebble and cash
   it in, one probe more. T 8 seed 3: the output reads 39 (level 2); R3 6, every window from the top gives 7.
3. Upward recursion, fixed depth 3: TC 0 overshoots and the error compounds: tau - exact up to +1, +3, +4 and max d 1, 3,
   5 at T 8, 12, 16 (seed 2). TC 1 undershoots (tau - exact -1..-3), max d 1 on most instances but 4 at T 16 and T 20
   seed 2 (there tau overshoots at level 11 anyway), 2 at T 20 seed 1.
4. MIN OVER DEPTHS 1..5 (HMIN 1, H 5) fixes it:
   exact tau: T 8 seeds 1, 2: Phi = exact W at every state, max d 0; T 8 seed 3: max d 1 (the level-2 output edge, 7/6);
     T 12 seed 2: max d 1, 16/16; T 12 seed 3: max d 1, 19/19; T 16 seed 2: max d 1, 27/27.
   recursion TC 0 (no exact values above the bottom): T 16 seed 2: tau = exact at 204 of 208 positions, +1 at 4;
     max d 1 (1354 of 16.7M pairs), 27/27.
   recursion TC 1: tau drifts down about 1 per 3 levels (-5 at T 16, -7 at T 20); max d 1 (6-563 pairs), 16/19 (T 12
     seed 3), 14/16 (T 12 seed 2), 24/27 (T 16 seed 2), 27/32 (T 20 seed 1).
   recursion TC 0 at T 20 (HMIN 1, H 5): seed 1: tau = exact at 205 of 256, +1 at 51; Phi <= exact + 1; max d 1 (3172 of
     31.5M pairs), 33/32. Seed 2: tau +1 at 4; max d 1, 26/26. Seed 3: tau +1 at 4; max d 2 (4 pairs), 32/32.
     m 16 over 8, T 10, seeds 1, 3: tau = exact everywhere, Phi = exact W at every state, max d 0, 21/21, 18/18.
   The size-2 deficits (T 20 seed 3): S = {115T (lev 9), 177L (lev 14, D 3)} or {177L, 184L}, Phi 5, exact 3; probes at
   22-24 (level 1). D(177) = 3: its explanation drops through a noise edge to level 2; with the anchor at level 9 or 14
   the windows (depths 1-5) stop at level 4 or above, the lie at level 2 is cashed in at its single-lie value, and the
   refutation that holds truths at level 1 in the context of 177 is invisible. Size-1 deficits are mostly the same
   with a probe 6-8 levels below the anchor (112L lev 8 / probe 38 lev 2; 234L lev 19 / probe 146 lev 11).
   recursion TC 0 at T 30 (HMIN 1, H 5; these bases extend the T 20 ones of the same seed):
     seed 1: tau - exact 0 at 209, +1 at 127, +2 at 40 (mean ~0 below level 11, 0.2-0.5 at 12-17, ~0.8 at 18-21,
       1.2-1.8 at 22-30: the recursion drifts UP about 1 per 10 levels); max d 1 but at 1.1% of pairs (T 20: 0.01%); 50/49.
     seed 2: tau +1 at 100 (levels >= 21); max d 4 (2 pairs; d 3 at 4, d 2 at 8); 33/32. The failure: S = {293L (lev 24,
       D 13), 325T (lev 26)}, Phi 19, exact 15. Probe 110 (level 8): truth -> keep {110T, 293L} (15), lie -> keep
       {110L, 325T} (10). Each pebble alone is fine; together they squeeze Duplicator at a variable 14-16 levels below
       both, linked to each by long noise edges. No window of depth 1-5 under level 24 can probe 110, and the cash-in
       at a single-lie value ignores the other pebble. The single-lie values tau are fine (<= +1); the PAIR values fail.
Reading.
- The one-sided window value works as a potential far better than any downward recursion, once (i) the unit clause
  y_0 = 1 is in every window and (ii) the value is the MIN over window depths 1..5 below the lowest pebble (fixed depth
  fails: window values are not monotone in the depth). With no exact value above the bottom levels, the largest deficit
  is 0-1 on 6 of 8 instances up to T 30, 2 on T 20 seed 3 and 4 on T 30 seed 2, and Phi(empty) is within 1 of R3.
  Per instance this is a checkable certificate R3 >= (Phi(empty) - d)/(d + 1) + 1, e.g. T 20 seed 2: d 1, R3 >= 13.
- Structural finding: single-lie values obey a depth-5 downward recursion WITH the full context above,
  tau(u) = min_{h <= 5} value of {u lies} in G_{lev(u)-h} (cash-ins tau below): exact at ~80-98% of positions, +1
  elsewhere up to T 20, +2 at 40 of 376 positions at T 30 (slow upward drift; TC 1 drifts down faster, -1 per 3 levels).
- What breaks: pair values. A held pebble can make a deep lie or truth far cheaper through long noise edges (uniform
  pointers reach every level), so cashing in a boundary lie at its single-lie value overestimates pair states, and the
  overestimate becomes a deficit once Spoiler probes the deep variable. These failures get bigger and more frequent with T
  (T 20: 0.01% of pairs, max 2; T 30: 1.1%, max 4), so no fixed window depth gives a uniformly bounded deficit.
What a proof would need now: (a) a potential whose cash-ins are PAIR values (the value of {u lies, x} for the held
pebble x, computed in u's own windows), well founded by the anchor level, with a step lemma for anchor shifts; and
(b) linear growth of the recursion (a Duplicator strategy for each window game; a fixed window assignment gives the
rigorous but loose explanation bound of the sixth pass, now with the full context above). Both are still about game values
on windows that reach the output, so neither is local upward. Nothing here is a proof.

# Eighth pass (2026-12-08, "Try pair cash-ins"): pair cash-ins (pair.c). The potential is exact up to +1. Not a proof
CORRECTION (ninth pass): the headline below (phi = W or W + 1 everywhere) is explained by two loopholes, not by locality:
(1) y_0 is always probe-able and a held y_0 put the anchor at level -1, so its window state was capped at the full-game
value (phi(empty) <= W + 1 and phi({x}) <= W + 1 hold trivially); (2) the window floor never rises, and Spoiler dives
to the bottom along noise pointers in 2-4 probes (dive.c). With (1) closed (pair_a0.c) the numbers barely change
(T 30 s1 49/49, m 8 T 45 49/48, still <= +1), which (2) explains. See the ninth pass.
Tool pair.c (pot.c with pair cash-ins; same instances, levels, clauses). Definitions:
- Window game G_lo: clauses of the gates at levels >= lo, the unit clause y_0 = 1, and, once a held pebble is below lo,
  every real clause on the held pebbles. Spoiler probes window variables only: levels >= lo, var 0, and the inputs
  (k-1, J[k]) of gates k at levels >= lo ("boundary" variables, so noise pointers reach any depth).
- CAP: a window state S holding a pebble below lo starts at phi(S) (PCAP 1; PCAP 2 caps only states with a held lie
  below lo and gives identical numbers), where phi(S) = min over h in [HMIN, H] of the value of S in G_{L(S)-h},
  L(S) = lowest held level (T if none). The cap of {u below, x} is the value of the PAIR in u's own deeper windows;
  pot.c capped only lies, at the single-lie value, ignoring x.
- Well founded by the anchor: phi for anchor L uses windows lo <= L - HMIN, whose caps use phi of anchors < lo.
  Order: for lo = -1..T solve G_lo, then phi for anchors lo + HMIN (all anchors <= HMIN - 1 after G_{-1} = full game).
- Phi = min of phi over subsets. No exact value is used except for anchors <= HMIN - 1 (levels -1, 0).
Soundness check: phi >= exact W at every state, every run (as it must: Spoiler restricted, Duplicator less constrained,
caps >= exact by induction).
Results (m 12 over 4 zero gates unless said, eps 0.1; "a/b" = Phi(empty)+1 / R3; d = largest one-step deficit):
  depths 1-5 (HMIN 1, H 5):
    T 8 s1, s2: Phi = W everywhere, d 0, 18/18, 16/16.  T 8 s3: d 1, 7/6 (the level-2 output edge, as before).
    T 12 s1: exact, d 0, 20/20.  s2: d 1, 16/16.  s3: d 1, 19/19.  T 16 s2: d 1 (928 of 16.7M pairs), 27/27.
    T 20 s1: d 1, 32/32 (pot.c 33/32).  s2: d 1, 26/26.  s3: d 1 (149 pairs), 32/32 (pot.c: d 2).
    m 16 over 8, T 10 s1, s3: exact everywhere, d 0, 21/21, 18/18.
    T 30 s1: d 1, 49/49 (pot.c 50/49).  s2: d 1 (17720 of 103M pairs), 32/32 (pot.c: d 4, 33/32).  s3: d 1, 46/46.
    T 40 s1: d 1, 57/57.  T 40 s2: d 1, 41/41 (1017 s and 1264 s, 3 jobs in parallel, ~5 MB each).
    Phi - W is 0 or +1 at EVERY state of every run. Share of +1: ~0.3-0.9% (T 20), 1.4-2.0% (T 30), 4.0-4.4% (T 40),
    concentrated at high anchors (pairs anchored in the top 5 levels: mean 0.4-0.6 at T 40). Max still 1.
  smaller depth (T 20 s3): H 3: d 1, 32/32; H 2: d 1, 32/32; H 1 (one window, floor one level below the lowest
    pebble): d 1, 33/32, Phi - W in {0, 1} (8% of states +1). H 1 on T 20 s1: 33/32; on T 30 s2: 33/32, Phi - W in {0,1}
    (16% +1). H 3 on T 30 s2: 33/32. Depth hardly matters once the cash-ins are pair values.
  Remaining deficit-1 cases: single-lie states with a long jump to an unreferenced variable, e.g. T 40 s2 {293L (lev
  24)}, phi 19, W 18, probe 86 (lev 6); with H 1 also the one-level floor lag ({102L lev 8}, probe 93 lev 7: the pair
  {93T, 102L} re-anchors one level lower than the window of {102L}).
Reading.
- IMPORTANT: once W <= Phi <= W + 1 at every state, deficit <= 1 is AUTOMATIC (for every probe p some b has
  cval_Phi >= cval_W >= W(S) >= Phi(S) - 1), and the lemma's bound (Phi(empty) - 1)/2 + 1 is weaker than the direct
  R3 >= Phi(empty). So the one-step check adds nothing new now; the finding is the SANDWICH W <= phi <= W + 1.
- Equivalent picture ("floor game", H 1): Spoiler has a floor f = (lowest level he has held) - 1; he may probe any
  variable at level >= f and any input of a gate at level >= f (so he follows wires, noise pointers included, to any
  depth); only clauses of gates at levels >= f count, plus y_0 = 1, plus all clauses once he holds a pebble below f;
  holding a pebble below f lowers the floor. Data: up to T 40 the floor game value is the exact value or one more.
  So long jumps to variables that no gate above the floor reads are worth at most one probe to Spoiler.
- The pot.c failure (pair squeeze through long noise edges, T 30 s2, d 4) is fixed. Wires (readers.c): J[293] = 128 and
  J[325] = 127 (both level 10); chains 126 -> J 118 -> J 111 -> 110 lead down to 110 (level 8), which no gate above
  level 8 reads directly. The windows under {293L, 325T} can probe 127 and 128 (boundary variables), and the pair caps
  then price the states in windows anchored at level 10, which reach 110.
What a proof would need now (both open):
 (A) Locality lemma: floor-game value <= W + c (Spoiler loses at most c probes by following wires). This is a
     Spoiler-side simulation; the data say c = 1 up to T 40 but the +1 share grows (4% at T 40).
 (B) A linear lower bound for the floor game (Duplicator against a wire-following Spoiler). Still a game on all levels
     from the floor up to the output, and noise pointers let Spoiler jump down along wires, so (B) is not local either;
     the floor only removes jumps to unread variables.
 Then R3 >= floor value(empty) + 1 - c. Nothing here is a proof.
Files: pair.c, readers.c (which gates read a variable); runs pair_T16s2.txt (with m 16 T 10 s1), pair_T20s3.txt, pair_T20s12.txt (T 20 s1, s2, m 16 T 10 s3,
T 12 s1), pair_T30s1/s2/s3.txt, pair_T40s1/s2.txt, pair_abl.txt (H 3, H 2, PCAP 2 on T 20 s3; H 3 on T 30 s2),
pair_H1.txt (H 1 on T 20 s3, s1, T 30 s2); scripts runpair1-3.sh.

# Ninth pass (2026-12-08, "Try the lemma"): the locality lemma. NOT proved. FALSE for the honest floor game
Target: "floor game value <= W + c" (Spoiler loses at most c probes by following wires). Tools: ufl.c (memoryless floor
game U against exact W, one fixpoint each; T 40 in 2 min), pair_a0.c (pair.c with the y_0 loophole closed), dive.c.
1. Loopholes in last pass's window games (pair.c):
   (a) y_0. Var 0 (level -1) is in every window and a held y_0 counted as a pebble below the window: the state was capped
       at its full-game value. So phi(S) <= 1 + W(S + y_0) and phi(empty), phi({x}) <= W + 1 trivially. Fix: a held y_0
       neither lowers the anchor nor triggers a cap (env A0, default on in ufl.c and pair_a0.c).
   (b) dive. A window floor never rises, and noise pointers from gates above the floor land uniformly below, so
       Spoiler reaches floor <= 0 in 2 probes (m 12, T 20/30/40 seed 1), 3 (m 8 T 45), 4 (m 8 T 60) and then plays the
       full game: window value <= W + O(dive) for a trivial reason. Data with (a) closed: still <= +1 (T 20 s1 32/32,
       H 1 33/32; T 20 s3; T 30 s1 49/49; m 8 T 45 49/48). Not evidence of locality.
2. Honest version: MEMORYLESS floor game U (ufl.c, H 1). At S Spoiler may probe p only if p is in P(L(S) - 1): lev(p) >=
   L(S) - 1, or p = 0, or some gate at level >= L(S) - 1 reads p (as k - 1 or J[k]); L(S) = lowest held level ignoring
   y_0 (T if none), recomputed after every move. Falsification = real clauses.
   Rigorous facts (short proofs):
   (F1) U >= W, and U is anti-monotone in the held set (the allowed set only grows when pebbles are added).
   (F2) Disconnection: if every held pebble other than y_0 is at level >= f + 1 and p (not 0) is outside P(f), then p
        shares no clause with any held pebble other than y_0. (Clauses of gate k are on {k, k-1, J[k]}: x = k and p an
        input means k reads p; p = k means lev(x) <= lev(p) < f; both inputs of k means lev(k) >= f + 1 reads p.)
   (F3) Reduction: if S has a W-optimal probe in its allowed set and U(K) <= W(K) + c for all K with W(K) < W(S), then
        U(S) <= W(S) + c (follow that probe; the W-minimizing kept set has smaller W). So a c-sandwich can only fail first
        at a "deep-only" state, where every W-optimal probe is outside the allowed set (1-8% of states here).
   (F4) Potential lemma: if no probe (allowed probes trivially) lowers U by more than d + 1 for Duplicator's best answer,
        then R3 >= (U(empty) - d)/(d + 1) + 1.
   Data, m 12 over 4 zero gates (m 8 over 4 where said), eps 0.1; "a/b" = U(empty)+1 / R3; e = max U - W over all states:
     T 8 s1-3: e 0, 1, 1 (18/18, 16/16, 7/6).  T 12 s2: e 1, 16/16.  T 20 s1: e 2, 33/32; s3: e 1, 32/32.
     T 30 s1: e 3, 51/49; s2: e 1, 33/32; s3: e 2, 46/46.  T 40 s1: e 3, 60/57; s2: e 2, 43/41.
     m 8 T 30 s1: e 1, 38/37; s2: e 3, 40/38.  m 8 T 45: e 4, 52/48.  m 8 T 60: e 6, 73/67.
   So the LOCALITY LEMMA (constant c) IS FALSE for U: the excess grows with T (about T/10; U/W about 1.05-1.09).
   Per-probe ("jump") deficit of U for the real game's probes outside the allowed set (DEF): max 1 at T 20 s1, s3,
   T 30 s1, T 40 s1, m 8 T 60 (163657 of 66.5M pairs); max 2 at m 8 T 45 (1128 of 27.6M). Certificate example m 8 T 60:
   d 1, R3 >= (72 - 1)/2 + 1 = 36.5 (true 67). With Duplicator FORCED to answer deep probes truthfully the deficit is
   up to 22 (T 20 s1) and 65 (m 8 T 60): at deep bottleneck variables Duplicator must lie.
3. General NOR circuits: the NOT chain (J[k] = k - 1 everywhere, JIN) breaks both statements. R3 = 7, 7, 8, 9 at T 4, 8,
   12, 20 (binary search with 3 pebbles), U(empty)+1 = 7, 9, 11, 15; e up to 7 and per-probe deficit up to 6 at T 20
   (from the empty state, probing a bottom gate: truth leaves 8, U(empty) = 14). So any proof must use the randomness:
   what a deep jump buys is a binary-search cut on a forced chain, and random bases have no long forced chains.
4. pair.c JUMP statistics (exact-optimal first probes, with the y_0 loophole, so only indicative): every state with
   phi = W has an exact-optimal probe inside its anchor window; when only deep probes are exact-optimal, truth is
   always a (weakly) best answer for Duplicator (T 20 s1, s3). Together with 2: deep W-optimal jumps are truth jumps,
   but deep probes in general need lies at bottlenecks.
Reading. Last pass's sandwich was an artifact (two escapes from the floor). For an honest local Spoiler the constant
sandwich fails and grows with T; what survives is the per-probe bound d <= 2 (to T 60), which with (F4) is enough for a
linear lower bound IF one also proves U(empty) = Omega(T). Both halves need the randomness (NOT chains break them).
What a proof would need now: (A') jump lemma: for S and a deep p outside P(L(S) - 1) an answer b with
U({p:b, x}) >= U(S) - 2 for each held x (subsets of S are fine by F1), which must say which deep variables are forced
lies and use that forced chains are short in random bases; (B) a linear lower bound for U(empty) (Duplicator against a
local Spoiler who must keep a deep pebble to keep the floor low). Nothing here is a proof.
Files: ufl.c (env H, A0, ANL (only lies lower the floor; untested), JIN, EX, DEF (per-probe check, prints examples)),
binaries ufl/ufl2/ufl3 (same source at successive stages; ufl3 = current); pair_a0.c (+ NOCHECK, JUMP also in pair.c);
dive.c; runs ufl_A0.txt, ufl_T30.txt, ufl_T40.txt, ufl_m8.txt, ufl_def.txt, ufl_def60.txt, pair_a0_T20.txt,
pair_a0_T30.txt (also m 8 T 45); scripts runufl1-2.sh.

# Tenth pass (2026-12-09, "Try the jump lemma"): PROVED for states with at most one pebble; pairs open (data: same bound
# everywhere). Main consequence: the floor game is the real game up to the dive length, so it localizes nothing
Setting: U = memoryless floor game of the ninth pass (H 1, A0 1, ANL 0). Deficit of a deep probe p (p not in P(L(S) - 1)):
U(S) - max_b cval_U(S, p, b). Tools: ufl4.c (RULES: deficits under fixed answer rules; RN 1 adds y_n = lie to propagation;
STRAT: Spoiler against a fixed rule), rt.c (PHI: explicit route-depth potential), ufl5.c (HOP: dive check), ufl6.c (HOP +
pair excess and which answer works), hstar.c (h* per instance). Runs rules_a.txt, rules_b.txt, hop_a.txt, hop_b.txt, hop_c.txt; scripts runrules.sh,
runhop.sh, runhop2.sh.
1. Which answer to a deep probe (max deficit; T 20, T 30, T 40 at m 12 s1; m 8 T 45, T 60 s1):
     truth                                             22, 41, 50, 46, 65
     unit propagation from the held pebbles, else truth 27, 37, 42, 45, 49   (gate clauses, y_0 a fact, y_n = lie)
       ... limited to <= 3 propagation steps           22, 25, 25, 45, 64
     the full game's best answer (argmax_b cval_W)     1, 1, 1, 2, 2       (2: 1222 of 26.6M, 397 of 60.1M probes)
     the floor game's own best answer                  1, 1, 1, 2, 1
   - Propagation is the wrong notion. Forced chains can be long and end in a dead end; committing to the forced lie hands
     Spoiler the dead end (T 8 s1: S = {57T, 69L}, closure of 14 variables down to 6 at level 0; lie at 6 -> cval 3,
     truth -> 13, W(S) = 12: he must walk the chain).
   - Where truth fails (truth deficit >= 2) the better answer is a lie, and p is NOT forced by propagation in 93-99.6% of
     those cases (T 20: 6105 of 6538; T 40: 58546 of 61750; m 8 T 60: 301857 of 303130). The lies that matter are ROUTE bottlenecks:
     all good lie routes of y_n (or of a held lie) pass through p once the held truths cut the others. T 8 s2: S = {97T},
     probe 74 (level 5): truth 3, lie 13.
   - First explicit potential, Phi(S) = min over lie sources (y_n, held lies) of the AND-OR route depth (as D(n): J-edges
     cost 1, k - 1 edges 0; Duplicator max at OR nodes, Spoiler min at AND nodes) with held truths as cuts (rt.c): Phi(empty)
     = D(n), but NOT a potential: per-probe drop up to 8 at T 8 (S = {90T, 110T}: Phi 9, W 2; a held truth also forbids lies
     at its inputs, e.g. 89, which the recursion ignores), and W - Phi ranges over [-9, 15].
2. Dive lemma (PROVED). P(g) = allowed set at floor g; lambda(g) = lowest level of a variable q >= 1 in P(g); greedy floors
   g_0 = g, g_{j+1} = lambda(g_j) - 1; h(g, p) = 1 + min{j : p in P(g_j)}. lambda(g) <= g - 1 for 0 <= g <= T (the first gate
   of level g reads the last variable of level g - 1 as k - 1), so h is finite.
   LEMMA. Let S = empty or S = {x} with x != y_0, p not in P(L(S) - 1), h = h(L(S) - 1, p). Then
       U({x}) <= h + max_b U({x, p:b}),    U(empty) <= h + max_b U({p:b}).
   So the deficit of p at S is <= h - 1 (<= h at S = {y_0, x}).
   Proof. Spoiler probes r_1, ..., r_{h-1}, p, where r_j is a variable of level lambda(g_{j-1}) in P(g_{j-1}), keeping x and the
   newest pebble (for S = empty, the two newest). lev(r_1) <= g_0 - 1 < lev(x) and levels decrease, so after r_j is held the
   lowest held level (y_0 not counted) is lev(r_j) = g_j + 1, the floor is g_j, and r_{j+1} (resp. p) is allowed. Allowed sets
   depend only on levels, so this works against every answer; a falsifying answer ends the game earlier. Chaining
   U(state) <= 1 + max_answer U(next state) gives U({x}) <= h + max_b U({x, p:b}). For S = empty the final state is
   {r_{h-1}, p:b} and anti-monotonicity (F1) gives <= U({p:b}). For S = {y_0, x}: U({y_0, p:b}) >= U({p:b}) - 1 >=
   U({x, p:b}) - 1 (y_0 is always allowed and must be answered 1). QED
   Monotonicity: g <= g' gives P(g) contains P(g'), lambda(g) <= lambda(g'), and by induction h(g, p) <= h(g', p). So every
   dive is at most h* = max_p h(T - 1, p), the dive from the empty state. Data: h* = 4 (T 20 s1), 3 (T 30 s1, s2; T 40 s1;
   m 8 T 30 s2), 4 (m 8 T 45), 5 (m 8 T 60). (Not proved: h* has a T-independent exponential tail; it is driven by the noise
   pointers of the top few levels: m 8 T 60 dives 59 -> 57 -> 55 -> 6 because its top levels have no deep noise pointer.)
   hstar.c computes h* directly; it equals the max over all floors and the largest h seen in the runs on every instance.
   Check: deficit <= h - 1 at every (state, deep probe) with <= 1 pebble, 0 violations
   (as it must).
3. Pairs (OPEN). For S = {x1, x2} the dive can keep only one of them. With B_i = max_b U({x_i, p:b}) and
   A = max_b min_i U({x_i, p:b}): the dive gives U(S) <= h + min_i B_i, the deficit is U(S) - 1 - min(U(S), A), so
   deficit <= h - 1 + E with the excess E = U(S) - h - A <= G = min_i B_i - A (swap gap). Also trivially deficit <=
   U(S) - W(S) (the full-game answer keeps every kept W value >= W(S) - 1, and U >= W), so only states with U - W >= h matter.
   - "Decisive" deep variables exist: G up to 21, 20, 12, 20, 16, 30, 19 (T 20 s1, T 30 s1, s2, T 40 s1, m 8 T 30 s2, m 8 T 45,
     T 60), e.g. T 40 s1 S = {233L, 244T} (level 19), p = 219 (level 17): U({233L, p:0/1}) = 11/31, U({244T, p:0/1}) = 58/8.
     But they sit at states with small U(S) (11 here), and E <= 0 at EVERY pair state of every instance: deficit <= h - 1
     holds everywhere (per-probe max deficit 1, 1, 1, 1, 1, 2, 1; deficit 2 only with h = 3).
   - Which answer achieves it (ufl6; m 12 T 30 s1, m 8 T 45, m 8 T 60): the max-min answer always (E max 0 everywhere). Not
     a fixed simple choice: the lower pebble's own best answer misses U(S) - h at 5084, 39617, 34928 (state, probe) pairs,
     the upper pebble's at 19549, 114761, 287526, the full game's best answer at 0, 28, 2248 (it can miss only where
     U - W >= h, which happens at large T). The two pebbles prefer different answers at 0.3-1.2M pairs.
   Missing for a proof: when b = 0 is bad for x1 and b = 1 is bad for x2, Spoiler (who cannot hold x1, x2 and p at once in
   U) should still win fast from S. The natural try (dive keeping x1, probe p, re-probe x2) fails because Duplicator may
   flip x2.
4. CONSEQUENCE. With the dive lemma (and the pair bound, if true) every real probe costs at most h* floor-game probes, so by
   (F4) R3 >= (U(empty) - h* + 1)/h* + 1, and U >= W: U(empty) and R3 agree up to the factor h* (2-5 here). So (B), "U(empty)
   = Omega(T)", is EQUIVALENT to the original lower bound up to that factor. The floor (and the windows of passes 5-9)
   localize nothing: noise wires give the base a dive length of 2-5 probes, and Spoiler crosses any floor that fast.
   Locality-based approaches are a dead end; the lower bound has to come from Duplicator's adaptive lie routes.
5. Next (open): an explicit route potential with held pebbles whose per-probe drop is bounded. D(n) is linear in the data
   (22, 33, 42, 43, 57 vs R3 32, 49, 57, 48, 67), and its growth is a statement about a random AND-OR recursion. Needed
   fixes to rt.c's Phi: (i) held pebbles constrain their neighbours (a held truth forbids lies at its inputs and readers),
   (ii) a forced chain that ends in a dead end must be charged its walking cost, not counted at depth 0, (iii) per-probe
   drops at route bottlenecks must be bounded, which is where randomness must enter (no deep bottlenecks; NOT chains have
   them and give R3 ~ log).

# Eleventh pass (2026-12-09, "Try route potential"): an explicit route potential. NOT a potential at T >= 20. NOT a proof
Tool: rt2.c (exact W plus a candidate potential Phi; per-probe deficit Phi(S) - max_b (falsified ? 0 : 1 + min_K Phi(K)) over
ALL states and probes, which if <= d everywhere gives R3 >= (Phi(empty) - d)/(d + 1) + 1; W - Phi; max deficit by distance
from the output level; REACH = states reachable when Duplicator answers by argmax Phi; DBGS/PV/DBGZ print one state's
propagation, source depths, the exact winning line and the route). Env MODE, FC, FT, NCUT, TOPK, KC, R, R2, AL, JC.
Final construction (MODE 4, defaults):
- Lie sources: y_n, held lies, and lies forced by one probe (S + z:truth falsifies a clause), charged 1.
- Depth of a source: AND-OR route depth as D(n): OR at X 1 gates claimed 0 (Duplicator max), AND at X 0 gates claimed 1
  (their true-1 inputs must lie; Spoiler min); J-edges cost 1, k-1 edges cost 0, dead end 0.
- Pebble budget: while following a route Spoiler holds the pointer and ONE other pebble c, so cuts come from one held
  pebble at a time (min over c). c itself cannot lie; a child forced true by c in one step kills an AND parent at once,
  but at an OR parent Duplicator may still route through it, and Spoiler must then drop c (two-state recursion: Dc1 with
  c held, Dc0 without).
- The output claim needs no pebble: its one-step consequences are permanent cuts, and at y_n's top OR level both held
  pebbles cut.
- Closure under forced probes: Phi(S) <= 1 + min_K Phi(K) over probes with a single non-falsifying answer (0 if one
  falsifies both ways).
What each step fixed (max per-probe deficit, T 8 m 12 seeds 1-3):
  plain route depth, held truths as cuts (rt.c)                         8 (s1)
  + propagation closure of the held PAIR (fixed truths cut, lies are sources)   26, 24, 26
      (joint propagation needs more than 3 pebbles: {99L, 101T} "conflicts at distance 1" through 98 and 100, both
       forced by 99, but the clause needs 101, 100, 98 and 99 held at once; W 15)
  fixed lies keep their own depth                                       6, 8, 3
  one cut at a time + one-probe joint consequences + forced closure     7, 6, 2
  two-state cut recursion                                               1, 6, 2   (s1: deficit <= 1 at EVERY (state,
                                                                                   probe): certificate R3 >= 5.5, true 18)
  output cuts                                                           1, 6, 2
Scale (final construction; "bulk" = held pebbles and probe all >= 5 levels below the output):
  T 12 s1, s2, s3: max 10, 12, 10; bulk 1, 1, 1.
  T 20 s1: max 19, bulk 1.  T 20 s3: 11, bulk 6 (4 at 7+).  T 30 s1: 15, 13 at 7+.  m 8 T 30 s2: 28, bulk 12-18.
  Mass, not just a tail: T 20 s3 has 96663 (state, probe) pairs at deficit 5; m 8 T 30 s2 123527.
  W - Phi in [-19, 15], [-9, 24], [-11, 18], [-25, 26]; Phi(empty) 22, 21, 33, 30 vs R3 32, 32, 49, 38.
Variants that do not help: k-1 edges cost 1 (KC 1: Phi(empty) 33-39 vs R3 16-20, deficits to 36; k-1 chains really are
cheap for Spoiler); an exact top window (TOPK 1-3: states with all pebbles in the top K levels valued by the game with Phi
below; the losses move just below the window); counting only states reachable under Duplicator's argmax-Phi answers
(~80% of states are reachable, bad ones included).
Mechanisms seen in exact winning lines (PV):
- Splitting a forced segment between two cuts. T 12 s2 {141T, 142T} (W 4, Phi 14): 142 is the J input of both 157 and 159
  on the top k-1 chain; Spoiler probes 156: truth -> evaluates 157, 158, 159 upward with 142 and falsifies y_n's claim;
  lie -> walks down with 141 (154 forced true, 155 and 148 forced lies, 148 contradicts y_n's claim). T 20 s1
  {241T, 253L} (W 3, Phi 22): both children of 255 (which y_n forces to lie) end up as held truths after one split probe.
- The output's requirements meet a held lie's upward consequences (T 8 s2 {99L}: W 4, Phi 9; 99L forces 108 false, the
  output claim forces 98 and 111, together 109, 110, and then 7, a dead end at level 0).
- False bottlenecks: T 30 s1 {373L} (Phi 32, W 30), probe 362 answered truth: Phi 16, W 29. The route model thinks 362 is
  a bottleneck; the real game has other ways around it.
Reading. The AND-OR route picture (one cut at a time, free output, forced closure) is close on small instances (T 8, the
bulk of T 12) but not the real game at T >= 20: it both invents bottlenecks and misses refutations (split probes on
forced segments, upward consequences meeting the output's needs). An explicit potential would need a much richer model
of what 3 pebbles can enforce. Together with passes 5-10, every potential/window/floor attempt has failed at scale; the
lower bound stays open. Literature worth checking next: Berkholz's lower bounds on k-consistency propagation depth.
Files: rt2.c (and rt.c), runs rt_a.txt (T 20 s1, T 30 s1), rt_b.txt (T 20 s3, m 8 T 30 s2), script runrt.sh.

# Twelfth pass (2026-12-10, "Search literature" + "keep pushing"): literature; at eps = 0 the game is local (not a proof)
## Literature (read: Berkholz CP 2014 arXiv 1406.4679; Berkholz-Verbitsky arXiv 1303.7077 (outline only); Buss-Thapen
## "A simple supercritical tradeoff between size and height in resolution" (width vs height section); search hits on
## Berkholz FOCS 2012 arXiv 1204.0775, Itsykson-Knop ITCS 2026, Razborov ECCC TR16-184)
- Rounds of the existential k-pebble game = depth of width-(k-1) refutations (Berkholz 2014 Lemma 2; Boolean version in
  Berkholz FOCS 2012). So R3 = depth of width-2 resolution of F_v.
- The certificate framework is Berkholz's "critical strategies" (Lemma 4: a chain H_1..H_l of families where every critical
  position of H_i is non-critical in some H_j, j <= i+1, gives l rounds). This is exactly our potential/deficit method.
- All known round lower bounds are for HAND-BUILT instances: Berkholz's counter gadgets (Omega(n^{k-1} d^{k-1})),
  Ladkin-Maddux (path consistency Omega(n^2), algebraic), Berkholz-Verbitsky co-wheels (arc consistency). Nothing on
  random instances or circuit-evaluation formulas.
- Buss-Thapen width vs height (Theorem 6: width < b/2 forces height >= a for their grid principle Gamma_{a,b}): a Delayer
  CLOCK invariant (a 0 in row s only if s <= t, t = number of f-queries), made possible by answering f-queries with FRESH
  columns. Our base is known to Spoiler (no hidden function), so the clock has no direct analogue; it is the same idea as
  "the lie descends at most c levels per probe".
- Supercritical width-depth tradeoffs (Buss-Thapen IPL 2026, used by Itsykson-Knop and Itsykson-Podolskii-Shekhovtsov via
  lifting/random walks) are about compressed/xor-ified formulas; not applicable.
## Route potential vs block width (runm.sh, m_a.txt, m_b.txt; eps 0.1, T 12, seeds 1-2)
  m 12 / 24 / 36 / 48: R3 20,16 / 23,23 / 27,22 / 22,18; Phi(empty) 13-16 throughout; max deficit 10,12 / 5,5 / 5,8 / 7,6;
  bulk (distance >= 5 from the top) 1 / 1-2 / 1 / 2-5. Not converging; Phi falls further below W as m grows (line costs).
  Short cycles (cyc.c): even at m 192, 43% of gates are on a cycle of length <= 6 and 99% within distance 2 of one (line plus
  pointers gives degree ~4), so "locally tree-like" is only an m -> infinity idealization.
## eps = 0 (unsmoothed random block bases): the game is LOCAL, but NOT reduced to one lemma (runeps0*.sh, e0_a-d.txt, runsep.sh, sep_a/b.txt)
Every locality failure of passes 5-11 came from noise pointers (dives). At eps = 0 pointers reach exactly one block down.
1. A STATIC-WORLD BOUND, and why it is usually EMPTY. Floor game U (ufl.c, H 1, A0 1): at eps 0 the allowed set of S is
   inside levels >= L(S) - 2 (plus y_0), so the lowest level ever held drops by <= 2 per probe. A Duplicator answering by ONE
   fixed world w (exact at every gate above level l, arbitrary values at level l, true values below, y_n lying) is beaten only
   by pebbling a level-l gate that w breaks, so U(empty) + 1 >= (T - l)/2 + 1, for the LOWEST level l = l_min whose values can
   flip y_n. CHECK (real2, ONLYCFG, CL): l_min = 1 only on m 12 T 10 s1-s2, T 20 s1, T 30 s5; otherwise 5 (T 20 s2, T 30 s2),
   17 (T 30 s3), 7 (m 16 T 20 s1), 33 and 35 of 40 (m 8 T 40 s1, s2). At eps 0 the deep dynamics FORGETS its input (ordered
   phase): y_n is fixed by the top few levels, yet R3 is still ~2T (m 8 T 40: 62-63). So the long game comes entirely from
   LAZY lies (routes whose off-route consequences are never propagated), as the honest-world test (6.) also shows, and U(empty)
   linear is NOT trivial: it is the original problem, now in a local game. With (F4): if every deep probe has deficit <= d in U,
   then R3 >= (U(empty) - d)/(d + 1) + 1.
2. DATA. U = W at every state on m 12 T 10/20/30 s1 and m 16 T 20 s1; U - W <= 1-2 elsewhere (T 10-30 s2-s4, m 8 T 40 s1-s2,
   m 16 T 20 s2), NOT growing with T (eps 0.1: U - W ~ T/10). Max deep-probe deficit (best answer): 0 or 1 on every instance,
   2 on m 12 T 20 s2; with H 2: 0-1. R3 ~ 2T at m 12-16, ~1.55T at m 8 (T 20: 45, 32; T 30: 57-59; m 8 T 40: 62-63).
   So at eps 0 the real game equals a local game (Spoiler descends <= 2 levels per probe) up to a factor 2-3, IF the jump lemma
   holds; a lower bound for the local game U is still needed (and is not trivial, by 1.). Neither is proved.
3. Which answer (ufl7/ufl9, env SEP, TEX, DLEX): truth fails badly (deficits 29-55) only at the output's FUNNEL: variables
   3-6 levels below the output through which y_n's lie must pass (T 20 s2, from the empty state: probes 197, 199 (lev 16),
   210 (lev 17): truth 12, 9, 6, lie 32-33 = U(empty) - 1). The S-independent default delta(p) = argmax_b U({p:b}) has
   deficit <= 1-2 once deep means >= 4 levels below (H 2) EXCEPT inside the funnel (m 8 T 40 s1: S = {317T (lev 39)}, p 288
   (lev 35): default truth 11, lie 58). With H 1 the default also fails at gap 3 by local bottlenecks ({69L lev 5}, p 40 lev 2).
4. SEPARATION (new, exact in the bulk). W({x, p}) = min(W({x}), W({p})) for every pair at level gap >= 4 on m 12 T 20 s2,
   m 12 T 30 s3, m 16 T 20 s1, gap >= 5 on m 12 T 30 s2, gap >= 7 on m 8 T 40 s1 (U: within 1). Every failure at gap >= 4 has
   the upper pebble within 2 levels of the output and the lower one 5-6 levels down (joint cuts of the funnel, -43 to -53).
   (W can only drop when a pebble is added, so ">=" is the content.) Far-apart pebbles never combine.
   Decomposition of the jump lemma: J2 (one deep probe from the empty state has an answer with U({p:b}) >= U(empty) - 1 - d;
   data d <= 1) + J1 (separation in U, gap >= 4, away from the funnel). Both are statements about U; neither is proved.
5. Route potential at eps 0 (rt2 MODE 4, runrt0.sh, rt0_a/b.txt): T 20 s1: deficit <= 1 at EVERY state and Phi <= W
   everywhere (certificate R3 >= 11, true 45). Elsewhere deficit <= 1 (0-3) in the bulk on m 12 (T 20 s2, T 30 s2, s3) and
   m 16, but 18-38 within 2-3 levels of the output (joint truth cuts of the funnel: {226T, 230T} W 4, Phi 21), TOPK 2-3 does not
   fix it, and m 8 T 40 s2 fails in the bulk too (20-22). Structured eps-0 bases (genjin.py, JIN): "vert" (J = same column one
   block down; a 4-cycle at every gate) fails in the bulk (4-8); "two", "half", "perm" are fine in the bulk. So any proof must
   use randomness (as NOT chains showed for eps 0.1).
6. Honest worlds are useless (real.c): Duplicator restricted to positions realizable by ONE world exact everywhere except at
   level 1 (2^m configs, y_n lie): value 5-6 vs R3 20-21, single-lie values flat (~4 at every level). Lazy lies are essential.
Reading. At eps 0 the game is local: U = W up to 2, separation exact in the bulk, deep probes worth <= 1, and the explicit route
potential has deficit <= 1 in the bulk at m >= 12; every failure sits in an O(1)-deep funnel below the output (joint cuts by
two held truths) or at m 8. But the deep circuit is ORDERED (forgets its input), so no consistent world explains the output from
deep down, and the length of the game is produced by lazy lie routes alone; there is no trivial half. A proof at eps 0 would need
(a) a top lemma for the funnel, (b) the bulk deficit bound for the route potential (needs randomness: the "vert" grid fails),
(c) D(n) linear for the AND-OR route depth at eps 0 (data: D(n) = T + 1). Then eps > 0, where noise pointers break locality.
Files: real.c, cyc.c, genjin.py, jin_*.txt, ufl7.c (binaries ufl7, ufl8, ufl9: SEP, TEX, DLEX added), runm.sh, runeps0.sh,
runeps0b.sh, runsep.sh, runrt0.sh; outputs m_a/b, e0_a-d, sep_a/b, rt0_a/b.
- real2.c (real.c + ONLYCFG: count the level-CL configs that flip y_n)

# Thirteenth pass (2026-12-11, "Fix the funnel"): an exact top window fixes the funnel at eps 0 (not a proof)
Tool rt3.c (rt2.c + three closures repeated until stable: FC forced moves; TOPK exact top window, pebbles on facts of y_0
(i = 1 or J[i] = 0) ignored when deciding "in the window"; MONO monotone closure Phi(S) <= Phi(S') for S' inside S, which W obeys
since Spoiler may drop pebbles) + MODE 5 (2-D route table Dct[c][i] with cut swaps and sideways lies) + RIG (rigid nodes).
Scripts runtopk.sh, runrt3.sh, runrt3b.sh, runw.sh, runw2.sh; outputs tk_a-c, r3_a/b, r5_a/b, w6_a/b, wk_a-d, wr_a-d.
1. Why the funnel fails (T 20 s2, rt2 DBGS/PV): a single truth {210T} (lev 17, 3 below the output) has W 5 but Phi 21, while
   W({210L}) = W(empty) = 31 (Duplicator must lie there). Spoiler's line uses two moves the route potential lacks:
   CUT SWAP (at an OR node whose input j is forced true by the held cut c, Spoiler probes j, drops c, keeps j; here 210 -> 230,
   and 230 then kills both 237's and 235's alternatives along a k-1 chain), and SIDEWAYS LIES (a lie at i, truly 1, under a
   parent p fixed to 0 by the output claim forces p's other input to claim 1: 233's lie under 234 (forced 0 by y_n) needs 226 to
   lie, and 226 is forced true by 210). Also pairs of truths near the output ({226T, 230T} W 4, Phi 21; {339T, 359T} on T 30 s2
   W 3, Phi 31), each harmless alone.
2. MODE 5 (explicit: Dct with cut swaps, sideways lies, free top with the D tables): fixes {210T} but NOT the pairs (deficit
   still 18-37 within 3 levels of the output on T 20 s2, T 30 s2, s3, m 16, m 8). Not a potential. Set aside.
3. Exact top windows alone (rt2 TOPK 4-8, no MONO) do not help: every surviving failure holds a useless pebble on y_1 (lev -1),
   which puts the state outside the window ({1T, 210T}). With MONO this artifact disappears.
4. MAIN RESULT. MODE 4 + FC + MONO + exact top window of 6 levels, eps 0 (REACH = states reachable when Duplicator answers by
   argmax Phi; certificate R3 >= (Phi(empty) - d)/(d + 1) + 1; Phi <= W checked everywhere on the deficit-0 cases):
     m 12 T 20 s1: deficit 0 at EVERY state, Phi(empty) 21, R3 >= 22 (true 45)
     m 12 T 20 s2: max 2 (4 states), REACH 2, Phi(empty) 17, R3 >= 6 (true 32)
     m 12 T 20 s3: 0 everywhere, R3 >= 22 (true 42);  s4: max 2 (2 states near the bottom), R3 >= 7.3 (40);  s5: 1, R3 >= 10.5 (36)
     m 12 T 30 s2: 1 everywhere, R3 >= 15.5 (true 58);  s3: 0 everywhere, R3 >= 31 (true 57)
     m 12 T 40 s1: 1 everywhere, Phi(empty) 41, R3 >= 21 (true 82);  s2: 2 (bulk, 1 state type), REACH 1, R3 >= 19 (true 74)
     m 16 T 20 s1: 0 everywhere, R3 >= 21 (true 42);  m 16 T 30 s1: 0 everywhere, R3 >= 29 (true 58)
     m 8 T 40 s1: 2 everywhere, R3 >= 13 (true 63);  m 8 T 40 s2: FAILS in the bulk (22 at lev 31-33, see 6)
   Window height needed: 3 suffices on T 20 s1, 4 on T 30 s3 (3 gives 25), 6 on T 20 s2 (4 gives 8). It does not grow from
   T 20 to T 40. The window costs Phi(empty) 0-4 against the route depth D(n) = T + 1 (17 vs 21 on T 20 s2, 37 vs 41 on T 40 s2).
   So at eps 0, m >= 12, the funnel is O(1) levels and everything below it is handled by the route potential with deficit <= 1.
5. eps 0.1 (same potential): m 12 T 12 s1, s2: deficit 1 (but the window is half the circuit); m 12 T 20 s1: 4, s2: 6; m 12
   T 30 s1: 13 in the bulk. Noise pointers still break the bulk, as before.
6. m 8 bulk failure (T 40 s2, {266T, 268L} W 10, Phi 33): Spoiler's line ends at {246L} (lev 30) with W 5: a single lie at 246
   reaches a unit-propagation conflict in 4 steps (246 -> 237 = NOT(236) -> 236 lies -> 239 lies -> 244 forced -> needs 236 = 0):
   a short dense cycle (236 feeds 237, 239, 244; 239 and 244 feed 245). RIG (nodes whose lie alone conflicts within r steps as
   permanent cuts; only 13 such nodes, 12 at distance 1) does not fix it and makes m 8 T 40 s1 much worse (19). Narrow blocks have
   local rigidity that the route potential does not see.
Reading. The funnel is fixed empirically at eps 0 for m >= 12: an exact window over the top <= 6 levels plus the monotone
closure turns the route potential into a valid potential (deficit <= 1 on reachable states on 9 of 11 instances, <= 2 on the
others; four instances have deficit 0 at every state, i.e. R3 >= Phi(empty) + 1 = T + 2). A proof now splits into
(a) a TOP LEMMA: the window game (top <= 6 levels, leaves valued by the route potential) has value >= D(n) - O(1) (data: loss
0-4); its mechanism is cut swaps, sideways lies under output-forced nodes, and joint truth cuts; (b) the BULK LEMMA: deficit <= 1
for the route potential at states with a pebble below the window (needs randomness; m 8 already fails by local rigidity);
(c) D(n) linear. Not a proof of any of them.

# Fourteenth pass (2026-12-11, "Prove the top lemma"): NOT proved. Reduced (proof below) to two one-pebble statements, both exact
# on 15 runs; their closed-form parts hold at T 100-200 for m >= 12
Tool rt4.c = rt3.c + HL/HG/HV (honest top world), HPOL (window policies), RESTRICT (formula restriction), PVH (Spoiler's line
against Phi), DUMPB (first-probe table + TL2/NDB/UPC/SP/FUNNEL checks), NDBONLY (closed-form checks at scale, no game solving).
Binaries rt4, rt4b-rt4i (successive stages; rt4i = current). Scripts runhw.sh, crit.sh, crit2.sh, runtl.sh, runfn.sh; outputs
hw_a/b, c2_a-d, tl_a-d, fn_a-d (FUNNEL form), sp_a-d (split form). Window K = 7 unless said.
1. Explicit top strategies, all FAIL:
   - Honest world (HL, HV): in window states Duplicator answers window probes by ONE world (exact above level L, one simple fault
     at level L refutable only through inputs below the window, y_n lying). T 20 s1, s3: value L + 2 (= 1 + route depth of the
     fault) with deficit 0 everywhere (L 16-18). T 20 s2: L 17, 16 give 12, 13; L 15 has no valid fault; L 14 gives 16 (free
     window 17). Failure line (PVH): {216T, 217T} (truths of the world) force 197; 197T forces 196 and 198, hence 199 = NOR(198, 196),
     which refutes the fault 209 through its input 199. A committed world turns its fault into a NEW free source with its own funnel.
   - Formula restriction. R3(F) >= R3(F|rho) for any partial assignment rho falsifying no clause (rigorous, standard: answer rho's
     variables by rho, play the F|rho strategy on the rest). With rho = an honest world on levels >= L: R3(F|w) = 1-7 (16-17 at one
     L on s2, s3) vs R3 32-45, because the restriction hands Spoiler ~8 free units at level L - 1 next to the new lie. Useless.
   - Lie-first / truth-first window policies: Phi(empty) 1-5.
   - The optimal window is LAZY: from the empty state it lies only on a chain of bottlenecks (T 20 s2: 255, 210, 199, 197); its
     argmax map breaks 12 gates.
2. First-probe structure (DUMPB). V = Phi_K(empty) = min(Phi_B(empty), min_p max_b (1 + Phi_K({p:b}))) (window recursion at the
   empty state). Write T(p), L(p) for the truth / lie values.
   - Lies: L(p) = 1 + min(D(p), V) at 235-480 of 240-480 nodes; exceptions are nodes pinned by the output claim (lie 4-12, truth
     free) or off by 1.
   - Truths are free (T(p) = V + 1) except on the FUNNEL: the bottleneck chain (truths whose unit propagation with the output
     claim conflicts; costs 8-37) and truths that cut the lowest bottleneck's lie routes (cost 1). Lowest funnel level: T - 0 .. T - 6.
   - Typically V = 2 + lowest level where a truth costs (Spoiler's best first probe is there and Duplicator concedes a lie at full
     depth): T 20 s1, s2, s5, T 30 s2, T 40 s2, m 16 T 20, T 30; not always (T 30 s3: lowest costly level 25, but V = 30 because
     those truths cost only 1). Losses D(n) - V: T 20 s1-5: 0, 4, 0, 0, 1; T 30 s2,
     s3: 1, 1; T 40 s1, s2: 0, 4; m 16 T 20, T 30: 1, 3; m 8 T 40 s1, s2: 2, 2.
   - Window height on T 20 s2: V = 17 for K = 6, 7, 8, 9; K >= 7 lowers its deficit to 1 (REACH certificate 9 instead of 6).
     K = 7 elsewhere: deficit 0 on T 20 s1, s3, T 30 s3, m 16 T 20, T 30; 1 on s5, T 30 s2, T 40 s2 (R3 >= 19); 2 on s4;
     m 8 T 40 s2 still 22 in the bulk.
3. LEMMA (top reduction, PROVED). Let the window be the levels >= T - K + 1. Suppose
   (H1) every window node p with max_b (1 + Phi_K({p:b})) <= V has an answer worth >= 1 + min(V, D(p) - c1);
   (H2) every node p below the window has an answer worth >= 1 + min(V, D(n) - c2).
   Then V >= min(Phi_B(empty), 1 + D(n) - c2, 1 + min D(p) - c1), the last min over the window nodes in (H1).
   Proof. V = min(Phi_B(empty), min_p M(p)) with M(p) = max_b (1 + Phi_K({p:b})): the closures decrease monotonically from Phi_B, so
   the final value of the empty state is min(initial, last window bound); the forced-move closure only adds probes already in the
   min, the monotone closure does not act on the empty state. A window node with M(p) > V gives >= V + 1; one with M(p) <= V gives
   >= 1 + min(V, D(p) - c1) by (H1); a node below gives >= 1 + min(V, D(n) - c2) by (H2). Every term is either >= V + 1 (impossible
   as the minimum) or one of the stated constants. QED
   Since D(p) >= lev(p) + 1 - delta(p): V >= min(D(n) + 1 - c2, lev* + 2 - delta - c1), lev* = lowest level of a window node
   with M(p) <= V. (A cruder FUNNEL form, F = all truths with T(p) <= V, is weak: one deep cost-1 truth (T 20 s4, node 57 at level 4)
   drags it to 6; such ties cannot lower V but the lemma cannot see that, hence the split into H1 / H2.)
   DATA (sp_*.txt): c1 = 0 on all 15 runs (vacuous on 2); c2 <= 1 (only T 20 s4, node 57); bound = V on 11 runs, V - 1 (T 20 s2),
   V - 2 (s2 K 9), V - 3 (T 30 s3; m 8 T 40 s2). Bound >= D(n) - 5 with K <= 7 (D(n) - 6 at K 9).
   So TOP LEMMA <= (H1) + (H2) + "the binding window nodes are O(1) deep". (H1) says a lie at a funnel node is worth its route depth
   (the funnel cannot be turned against a held lie); (H2) says single truths below the window are nearly free.
4. Closed-form parts at scale (NDBONLY; T 100, 200; m 8, 12, 16; seeds 1-3):
   - One cut: cutting any single node >= 2 levels below the output lowers D(n) by <= 1 for m 12, 16 (6 of 6); m 8 has deep single
     cuts with loss >= 2 (depth 17, 24, 124): narrow blocks have deep bottlenecks (cf. the m 8 bulk failure).
   - Route-depth defect lev + 1 - D(p) in {0, 1} for m >= 12 (up to 5 at m 8); D(n) = T + 1 (T once).
   - Unit propagation from {one truth, output claim}: conflicts within distance <= 15 only at depth <= 8 (mostly <= 3). (A single
     truth's propagation climbs <= ~10 levels except at levels 1-2, where it is the forward evaluation of the circuit from the
     level-1 NOT chain, i.e. consequences of the facts.)
   These are the closed-form shadows of (H2) (one-cut route depth) and of the funnel's depth (bottleneck chain = short conflicts).
   Not measured at scale: the game-level parts (H1, cost-1 cutters, forced-move chains into the funnel).
Reading. Not a proof. The top lemma is now a statement about one-pebble positions: (H1) funnel lies keep their route depth,
(H2) single deep truths cost <= 1, and the funnel (window nodes where both answers are below V + 1) is O(1) deep. All three are
exact on 15 runs; (H2)'s route-depth core and the conflict depth hold at T 100-200 for m >= 12. Committed worlds and formula
restrictions cannot replace the lazy top (a committed world's fault is a new free source with its own funnel). Most tractable next
piece: the closed-form "no deep single-cut bottleneck" for the random AND-OR route DAG (killing spreads up through an OR node only
when both options die, which needs reconvergence; m 8 fails, so the proof must use m).

# Fifteenth pass (2026-12-11, "No deep bottleneck"): FALSE for the MODE 4 one-cut rule (takeovers, not real in the game);
# with the corrected DROP rule PROVED, conditional on (W') below (no gap-2 OR node except level-first ones)
Tool rt4.c (binaries rt4j-rt4r): NDB2 (damage sets per cut and level), NDB3 (worst cut, damage map), WL (exact W of {c truth},
{v lie}, {c truth, v lie} vs the model), ORP (one-cut depth with the re-pebble rule; ORD = drop rule), WGAP ((W') violations).
Notation. Defect delta(v) = lev(v) + 1 - Dc0[v] (>= 0). In defect form the route recursion is a min/max path game: OR (X 1):
delta(v) = min over options of delta'(j), AND (X 0): max over true-1 inputs; delta'(j) = delta(j) + 1 for the chain input of a
level-first node (block-boundary penalty), else delta(j). Damage of a cut c held as its true value: lam(v) = Dc0[v] - Dc1[v].
1. FACTS (proved, short):
   - LEMMA T (true-1 cuts are harmless): if X[c] = 1, lam(v) = 0 for every v other than c and its readers. (The readers are
     exactly the nodes c forces in one step; OR parents of forced nodes use Dc0; they are X 0, so no AND parent uses them; c
     itself is X 1, so it is no OR option.) Checked: 0 violations over 2.2-3.9M node checks per instance (the only exceptions are
     the output-forced input of y_n, whose Dc1 is recomputed but never used).
   - FLOOR: the minimum defect of a level never decreases going up (first node: chain option +1, J option >= floor; then
     induction along the chain). D(n) = T + 1 - (number of floor rises) - (defect of n above the floor). Floor rises in data:
     m 8: 3 per 100 levels; m 10: 6 per 2000; m 12: 4 per 4000; m 16, 20: none in 3000. (This reduces (c) "D(n) linear" to the
     floor population rarely dying out.)
2. With the MODE 4 one-cut rule (rt2/rt3 routeD1: Spoiler keeps the cut through every OR choice), "no deep bottleneck" is FALSE:
   - Damage of 2 or more (S) is born only at OR readers of a true-0 cut whose other option is unavailable (NOT gate: the first
     node of the next level points at the cut, which is the last node of its level) or 2 worse (boundary penalty). Births: ~1%
     of true-0 cuts. Usually S dies within 2 levels, but once it has ~m/2 nodes it takes over whole levels (bootstrap: an OR node
     with both options damaged is damaged), and a fully damaged level stays fully damaged forever (min lam per level is
     non-decreasing, like the floor).
   - Deep takeovers: m 12 T 200: seeds 7 (cut at depth 76, loss 125 of D(n) 200) and 9 (depth 175, loss 27) of 20; m 8 T 40:
     28 of 400 instances; m 10, m 12 T 40: 2 of 400 each. In MODE 4 this makes a per-probe deficit of ~74 at the empty state of
     m 12 T 200 s7, so the MODE 4 BULK LEMMA IS FALSE at large T. With a positive takeover rate per level, the route model would
     even predict sublinear R3 for T >> 1/rate (binary search over bottlenecks).
   - NOT REAL: exact game on the four T 40 cases (WL): W({cut truth}) = W(empty) (72, 78, 69, 41) where the model loses 27, 33,
     25, 27. The dead zone next to the cut is real (W({c T, v L}) = 0-4 at c's readers, = model), but one level up the model is
     wrong: at the OR node 333 (both options dead with c held) the model gives depth 1, the exact game 49 = W({333 L}).
   - Why: at an OR node v Spoiler holds (v, c) and probes an option; if Duplicator answers it truthfully, the other option must
     lie, and following it needs v, the answered option and the other option pebbled at once, so c is DROPPED. Re-pebbling c
     does not help: Duplicator may then answer c with a lie. (Charging k-1 edges, KC 1, does not remove the takeovers: losses
     66-106; a +1 re-pebble charge only shrinks them: 16-29, 86.)
3. DROP RULE (ORD): with a cut held, a two-option OR node is worth min over the first-probed option f of max(A_f, B_o), where A =
   value with the cut, B = value without it (Dc0) of the other option o; one-option OR and AND nodes as before. Data: losses at
   depth >= 2 vanish everywhere (m 10, 12, 16 at T 40 and 200; m 8 T 100: only loss 1 at depth 2-4); the four takeover cuts have
   loss 0, matching the exact game. 50 instances (m 8-16, T 100-200): no cut at depth >= 2 with loss >= 2; every two-option
   OR node with lam >= 2 has gap >= 2 (0 violations).
4. LADDER LEMMA (proved, deterministic, drop rule). For v not c and not a reader of c:
   (A) OR v with two available options: lam(v) >= 2 implies gap(v) = |B_1 - B_2| >= 2 and the better option j* (larger B) has
       lam(j*) >= 2. Proof: Dp[v] = min(max(A_j*, B_o), max(A_o, B_j*)) >= min(max(A_j*, B_o), B_j*) and Dc0[v] = B_j*.
   (B) AND v: lam(v) <= max over true-1 inputs of lam. (C) one-option OR: lam(v) = lam(option) (0 if the option is forced by c).
   So lam(n) >= 2 for a cut 2 or more levels below gives a path n -> ... -> a reader of c through nodes with lam >= 2, alternating
   OR (X 1) and AND (X 0), whose OR nodes are single-option (NOT gates = level-first nodes whose pointer hits the last node of
   the level below; output-forced neighbours at the top) or two-option with gap >= 2. In defect form gap(v) = |delta(v-1) -
   delta(J[v])| for non-first v, so under
   (W') every non-first two-option OR node has gap <= 1,
   ALL OR nodes on the path below the top two levels are LEVEL-FIRST nodes, and if X[n] = 1 then lam(n) <= gap(n) <= 1 for every
   cut. (Also X[c] = 0 by Lemma T.)
5. PROBABILITY (proved under (W')). From a level-first node f_t the path goes to an AND node w at level t - 1 (last_{t-1} or
   J[f_t]) and then to the next first node: f_{t-1} only if w is the second node of level t - 1 (J[f_t] hits it: 1/m), or f_{t-2}
   via J[w] (1/m for w = last_{t-1}, 1/m for w = J[f_t]). Each step uses fresh pointers at levels t, t - 1 only (disjoint across
   steps), so a ladder shape with a one-level and b two-level steps has probability <= m^-a (2/m)^b. The top (X[n] = 0: J[n] must
   be first_{T-1}, or one output-forced single-option step) costs <= ~1/m; the bottom connection to the cut is free (it picks c).
   Hence
       P(some cut >= h levels below the output has drop-rule loss >= 2, and (W') holds) <= (C/m) r(m)^(h - c0),
       r(m) = (1/m + sqrt(1/m^2 + 8/m)) / 2:  r(8) = 0.57, r(12) = 0.45, r(16) = 0.39, uniformly in T.
   (W') is NOT always true: violations (non-first two-option OR nodes with gap 2) occur at 0.002 per level for m 12-20 (about 0.4
   per instance at T 200; 0.006-0.008 at m 8-10). A violation is just one more possible rung (the ladder must still hit it with a
   pointer); a full proof needs a sparsity/mixing bound for violations, a statement about the defect process.
Reading. Closed-form "no deep bottleneck" is proved for the corrected (drop-rule) one-cut model, up to sparsity of (W')
violations; it is false for the old MODE 4 rule, whose takeovers are not real in the game. CONSEQUENCE for the program: the
route potential must use the drop rule (MODE 4's bulk lemma fails at large T on ~10% of m 12 instances), and its validity
(deficits, top window, H1/H2) must be re-checked with it. Bonus: (c) reduces to floor rises being rare.

# Sixteenth pass (2026-12-11, "Re-check potential"): MODE 4 with the drop rule (rt4.c env DROP=1, binary rt4s); runds.sh, ds_a-e.txt
Window K = 7, forced moves, monotone closure; REACH max deficit and certificate (R3 >= (Phi(empty) - d)/(d + 1) + 1):
  m 12 T 20 s1-5: 0, 1, 0, 2, 1 -> 22, 9, 22, 7.3, 10.5 (true 45, 32, 42, 40, 36); T 30 s2, s3: 1, 0 -> 15.5, 31 (58, 57);
  T 40 s1, s2: 1, 1 -> 21, 19 (82, 74); m 16 T 20, T 30: 0, 0 -> 21, 29 (42, 58); m 8 T 40 s1: 2 -> 13 (63); s2: 22 (bulk).
  Unchanged from the old rule on these (no takeovers there). H1/H2 (SP lines): c1 = 0, no bulk binding node, everywhere.
Takeover instances (old -> drop): m 8 T 40 s163: Phi(empty) 33 -> 41, max deficit 30 -> 1, certificate R3 >= 21 (true 79);
  s44: 25 -> 40, 22 -> 23; s71: 25 -> 41, 22 -> 25; m 12 T 40 s9: 25 -> 41, 20 -> 25. Old rule: H2 fails there (cNDB 9-17).
Remaining failures under the drop rule = a SECOND model gap, "self-cuts": a lie at an AND position (x = 0, claimed 1) forces
its true-0 input to the truth, which cuts its own route. m 12 T 40 s9, S = {293T, 335L} (Phi 28, W 5): exact line probes 334
(truth), forcing 320 to lie; 320 = NOR(319, 316) claimed 1 pins 316 = 0, and 317 = NOT(316), so 319 -> 318 -> 317 dies in ~5
rounds, while the route depth of 320 is 27. (The old rule hid this through the outside cut 293, which forces 316 in one step.)
Fix (not implemented): in the AND rule, continue with the true-0 input as a cut (one-cut recursion per AND node, O(n^2)).

# Paper (2026-12-11)
Section 22 "Bounded-memory deduction on block bases" added to paper.tex: Prop 258 (3 values: R3 <= D(n)(ceil log2 n + 2) + 2),
Conj 259 (R3 >= cT at eps 0, m >= m0), Lemma 260 (potential certificate), Lemma 261 (floor), Lemma 262 (true-one cuts),
Lemma 263 (ladder, drop rule), Thm 264 (no deep bottleneck under (W)), Lemma 265 (top reduction), Table 1 (takeovers vs exact
game), certificates table, self-cut gap. Abstract item (4), intro, status, checks, README updated; rt4.c in
verification/exploration/deduction/. Theory d78a039 (branch sequential-nor-combined, local only); Locals 6700012 (branch
sequential-nor-paper, NOT pushed). 203 pages, clean build.

# Seventeenth pass (2026-12-12/13: the self-cut fix and suite re-run): rt5.c, a 2-D one-cut
# route-GAME table; scripts runsc.sh, runsc2.sh (cases c d m n); outputs sc_*.txt, s2_c/d.txt, e1_m/n.txt, e1_c/d.txt
Tool rt5.c (copy of rt4.c; rt4.c unchanged = the paper's version). Binaries rt5a (bits 1-15), rt5b/c (+PRX structure dump,
RTH reach threshold), rt5d (+16/32/64), rt5e (+128), rt5f (+256), rt5g (+WDUMP: per level, exact W({i lie}) vs E[0][i]).
Table Et[c][i] = value of a local route game with the lie at i and the truth at c held (c = 0: no cut). It is the GREATEST
fixpoint of the cell rule below, by Gauss-Seidel sweeps from INF = 250 (4-7 sweeps). Bk[c][j] = j == c or j forced true by c in
one step; held truths copy row c into Dc1 (routeD1); held lies still use the drop-rule recursion (routeD1o); Dc0 := row 0.
SELF bits (environment SELF; ETC = charge per cut swap, default 0; UPC = up-edge charge 1; BNH = bottleneck depth 8):
   1 AND self-cut: at an AND lie i (X 0, claimed 1) with true-0 input o, continue in the true-1 input j with o as the cut.
   2 OR truth branch: probing option f, the other option o is followed with f as the cut (not without a cut).
   4 OR option blocked by c (forced true): the branch through it is free (-1 = ignored in the max).
   8 AND clamp with the no-cut row (min(E[c][j], E[0][j])).
  16 UP: an AND lie forces its parents to 0: X[p] 1 -> the lie moves up to p (keeping c); X[p] 0 -> swap the cut to p.
  32 JOINT: c a truth-0 parent of i, i claimed 0 -> c's other input s is forced to 1: X[s] 1 -> swap cut to s; X[s] 0 -> sideways
     lie at s (keeping c).
  64 CO-INPUT: c, i inputs of one parent p, X[c] 0, i claimed 0 -> p forced to 1 = a lie; it moves up to p.
 128 BOTTLENECK closure: E[c][i] <= 1 + max(E[d][i], min(E[c][d], E[0][d])) for d at most BNH levels below i (up to 1 above):
     Spoiler holding (i lie, c) probes d; truth -> keep (i, d); lie -> keep (c, d lie) or (d lie).
 256 TWO-LIE companion: a lie s claimed 1 forced by (i, c) (the JOINT sibling or the CO-INPUT parent) forces truths w (from
     Lst/Lls = truths forced in one step by a lie at s); Spoiler keeps (i, w).
SELF 0 reproduces rt4 MODE 4 + DROP exactly (same Phi, same deficits).
1. DIAGNOSES (each fixed by the bit named).
   - Self-cut alone (bit 1, SELF 1/15) fixes {293T, 345L} on m 12 T 40 s9 (Phi 29 -> 2 at that state) but other reach states
     keep deficit 23-26: the lie escapes UP (an AND lie pins its parents) or SIDEWAYS through a joint truth. Bits 16/32/64.
   - SELF 127 leaves deficit 3 on s9: a REAL short bottleneck (cut 293 kills lie 345 four levels up, exact W 47 -> small).
     Bit 128 handles it.
   - m 8 T 40 s71 and s2 under SELF 255 keep deficit 22: a TWO-LIE mechanism (sideways lie 211 forces truth 212, which cuts the
     lie's route). Bit 256.
   - s71 has a REAL deep bottleneck (WDUMP): exact single-lie value at level 31 is 26-30 against 41 at levels 24-26; E[0] there
     is 8-9 against 25 (the table overstates the damage), which is why Phi(empty) drops to 17-24 on s71.
2. RESULTS on the hard instances (max REACH deficit d / certificate R3 >= (Phi - d)/(d + 1) + 1; true R3 in brackets):
     instance          SELF 0 (= 16th pass)  SELF 127        SELF 255 ETC 0   SELF 511 ETC 0   SELF 511 ETC 1
     m12 T40 s9 [73]   25 / 1.6              3 / 10.5        1 / 19.5         -                0 / 39  (Phi 38)
     m12 T20 s2 [32]   1 / 9                 1 / 8.5         1 / 8            -                1 / 9   (Phi 17)
     m8  T40 s44 [70]  23 / 1.7              1 / 19          0 / 35           0 / 34           0 / 38  (Phi 37)
     m8  T40 s2  [62]  22 / <2               25 / 1.5        22 / 1.6         1 / 18           0 / 38  (Phi 37)
     m8  T40 s71 [42]  25 / 1.6              25 / 1.5        22 / 1.7         2 / 6 (Phi 17)   2 / 8.3 (Phi 24)
   ETC 1 (a swap costs one round) raises Phi(empty) everywhere (bit 256 with ETC 0 lets the table swap for free) and is the
   chosen setting.
3. STANDARD SUITE (runsc2.sh c d, plus m12 T20 s1 by hand; e1_c.txt, e1_d.txt) with SELF 511 ETC 1, against the sixteenth
   pass (rt4s, MODE 4 + DROP) and SELF 255 ETC 0 (s2_c.txt, s2_d.txt). Entries: max REACH deficit d / certificate:
     instance [true R3]   16th pass   SELF 255 ETC 0   SELF 511 ETC 1   (Phi(empty) last)
     m12 T20 s1 [45]      0 / 22      0 / 22           0 / 22   (21)
     m12 T20 s2 [32]      1 / 9       1 / 8            1 / 9    (17)
     m12 T20 s3 [42]      0 / 22      0 / 22           0 / 22   (21)
     m12 T20 s4 [40]      2 / 7.3     1 / 11           1 / 11   (21)
     m12 T20 s5 [36]      1 / 10.5    0 / 21           0 / 21   (20)
     m12 T30 s2 [58]      1 / 15.5    0 / 30           0 / 31   (30)
     m12 T30 s3 [57]      0 / 31      0 / 30           0 / 30   (29)
     m12 T40 s1 [82]      1 / 21      0 / 42           0 / 42   (41)
     m12 T40 s2 [74]      1 / 19      1 / 18.5         1 / 19   (37)
     m12 T40 s9 [73]      25 / 1.6    1 / 19.5         0 / 39   (38)   takeover instance
     m16 T20 s1 [42]      0 / 21      0 / 21           0 / 21   (20)
     m16 T30 s1 [58]      0 / 29      0 / 29           0 / 29   (28)
     m8  T40 s1 [63]      2 / 13      1 / 18           1 / 19.5 (38)
     m8  T40 s163 [79]    1 / 21      1 / 19.5         0 / 41   (40)   takeover instance
     m8  T40 s44 [70]     23 / 1.7    0 / 35           0 / 38   (37)   takeover instance
     m8  T40 s2  [62]     22 / <2     22 / 1.6         0 / 38   (37)
     m8  T40 s71 [42]     25 / 1.6    22 / 1.7         2 / 8.3  (24)   takeover instance, real deep bottleneck
   SELF 511 ETC 1 is never worse than the sixteenth pass on these 17 instances. Max deficit 0 on 12, 1 on 4 (all certificates
   >= 9, about T/2 or better), 2 on s71. Where d = 0 the certificate is Phi(empty) + 1 ~ T + 1, about half the true R3 (the
   2T is the binary-search factor the potential does not see). All five instances that failed in the bulk before (s9, s44, s2,
   s163, s71) now have d <= 2. Runtime 13-115 s, ~3 MB per run; the table is (n+1)^2 ints (1 MB at n 500).
Reading. Not a proof. Each certificate is a valid lower bound for its instance (Lemma 260 needs only the measured deficits,
not how Phi is built), so these are 17 computer-checked bounds R3 >= ~T/2 at eps 0, but the potential is now the value of a
local ONE-LIE-ONE-CUT ROUTE GAME (nine move types, greatest fixpoint), and a proof of "deficit <= 1 per probe" would be a case
analysis of one 3-pebble round against this cell rule, plus a probability bound on how often its value drops (the bottleneck
closure, bit 128, and the two-lie moves, bit 256, are where the table depends on the instance). Open: (i) s71, where a real deep
bottleneck exists (exact single-lie W 26-30 at level 31 vs 41 below) and the table overstates its damage (E[0] 8-9 vs 25); a
two-cut or "cut plus companion lie" row is the natural next refinement; (ii) m 8 and eps 0.1 bulk (not re-run here); (iii) the
deficit-1 cases (m12 T20 s2, s4, T40 s2, m8 T40 s1) were not diagnosed.

# Eighteenth pass (2026-12-16, the instance s71): s71's deficit is a bottleneck FUNNEL, cured by a taller exact top window;
# with exact windows top 13 + bottom 5, deficit 0 on 16 of 17 suite instances (s71: top 17). NOT a proof; nothing committed.
Tools (rt5.c; rt5g.c = the source behind binary rt5g; binaries rt5h (traces), rt5i (units), rt5j (TOPSET), rt5k (BOTK)):
  ETRACE="i [c]"  follow the table's best move from cell (c truth, i lie); every candidate move is printed with the cell it leads
                  to (for a max, the binding branch) and the exact W of each state on the way.
  WDUMP="lo hi 1" one line per node: exact W({i lie}) vs E[0][i].
  UN              units per round: pointer edge UN, chain edge KC, a probe costs UN in Phi's cval (the exact W still counts
                  rounds); certificate (Phi - d)/(d + UN) + 1. UN 1 reproduces rt5g exactly (checked on s71).
  TOPSET=1        window states start at infinity: game value with Phi paid when play leaves the window (may RAISE Phi).
  BOTK=b          exact BOTTOM window: states whose non-fact pebbles all lie at levels <= b, same closure as TOPK.
  Scripts: runu.sh (units), runk.sh (K, BK, TS windows; rt5k). Outputs: wd71.txt, u71_*.txt, k71_*.txt, ks71_*.txt, k13_*.txt,
  k13s_*.txt, b_*.txt, f_a-d.txt.
1. CALIBRATION on s71 (SELF 511 ETC 1). Exact single-lie values: 41 at levels 23-26, 15-41 at 27-30, 26-30 at 31, then about
   +1.5 per level up to 38-41 at 39. The table has the same shape: 23-25 at 23-26, 14-16 at 31, +1 per level to 23 at 39.
   Ratio W/E 1.6-1.9 everywhere. Exact R3 is only 42 ~ T + 2 (other m 8 T 40 instances: 62-79): the bottleneck is real and
   halves R3. So Phi(empty) 24 is this potential's usual scale (about R3/2 + 3); the defect was d = 2, not Phi. (The 17th pass
   said the table "overstates" the bottleneck: true for ETC 0, not for ETC 1.)
2. THE 9 DEFICIT-2 PAIRS all probe 238 (level 29) with one lie on 265's main route (265 or 254) and a second lie at levels
   27-30. After 238T Spoiler keeps {238T, x L}: e.g. x = 247, table 13, exact 27 = W(S); Phi(S) = E0[265] = 16. Traces:
   under the cut 238, 247's route runs 247-246-245-244-243 (four chain edges: free in the table, exact 27 -> 26 -> 26 -> 26
   -> 25) and joins 265's route at 245; 265's route reaches 245 over two pointer edges 262 -> 255 -> 245 (table -2, exact
   26 -> 26). Near a bottleneck the exact value of a lie depends on its height above the bottleneck, not on edge counts.
3. FRACTIONAL CHAIN COSTS (UN 2, 3, 4 with KC 1, ETC = UN; chain edge = 1/2, 1/3, 1/4 round): Phi(empty) rises to 32, 29.3,
   28 rounds, but max deficit 9, 11, 13 units (4.5, 3.7, 3.25 rounds), certificates 6.0, 6.5, 6.8 (vs 8.3). Worst states {x L, 257L},
   probe 244: long chain runs, which the game crosses by binary search (log cost), are charged linearly. Same lesson as the
   KC 1 failure in the early passes. Dropped.
4. TALLER EXACT TOP WINDOW (closure min(table, game), as before) on s71: K 7, 9, 11: d 2 (R3 >= 8.3); K 13: d 1 (60 pairs),
   12.5; K 15: d 1 (5 pairs), 12.5; K 17, 19: d 0, R3 >= 25.0 (exact 42). K 17 = window from level 24 = all levels whose
   exact single-lie value is below 41 (27-40) plus a margin of 3 levels. Phi(empty) stays 24 (the window never lowers it here).
   TOPSET (window may raise Phi): Phi(empty) only 24 -> 25 (inside the window Spoiler can always probe below it and leave at
   the table's price, ~24), and it adds deficit-1 pairs at the top of other instances (K 13: d 1 on 8 of 10 T 30/40 runs,
   certificates 15-21 instead of 29-41). Dropped.
5. m12 T20 s4: its six deficit-1 pairs are at levels 1-4 next to the facts (S = {26T or 28T, 41L/42L/54L}, Phi 3, W 2, probe
   27). Exact bottom window BOTK 5: d 0, R3 >= 22 (BOTK 3: still 2 pairs).
6. SUITE with exact windows top 13 + bottom 5 (SELF 511, ETC 1, UN 1; f_a-d.txt; d / certificate, true R3 in brackets):
     m12 T20 s1-s5 [45 32 42 40 36]:  0/22  0/18  0/22  0/22  0/21      m16 T20 [42]: 0/21
     m12 T30 s2, s3 [58 57]: 0/31  0/30      m16 T30 [58]: 0/29
     m12 T40 s1, s2, s9 [82 74 73]: 0/42  0/38  0/39
     m8  T40 s1, s163, s44, s2 [63 79 70 62]: 0/39  0/41  0/38  0/38
     m8  T40 s71 [42]: 1/12.5 (60 pairs); with top 17: 0/25
   Every certificate is now Phi(empty) + 1, which is the table's E0[n] + 1 ~ T + 1, i.e. 49-62% of the true R3 (s71: 60%).
   Gains over the 17th pass: m12 T20 s2 9 -> 18, s4 11 -> 22, m12 T40 s2 19 -> 38, m8 T40 s1 19.5 -> 39, s71 8.3 -> 25.
   CAVEAT: at T 20 the two windows cover 19 of the 21 levels, so the T 20 rows say almost nothing about the bulk; the evidence
   for the bulk is the T 30 and T 40 rows (windows cover 19 of 31 and 19 of 41 levels). Runtime 14-215 s per run.
Reading. Not a proof. The empirical picture is now: exact window at the output (height = funnel of the deepest bottleneck
plus ~3 levels), exact window at the facts (5 levels), and in between the one-lie-one-cut route-game table with per-probe
deficit 0 on every instance tested (eps 0, m 8-16, T 20-40). The bottleneck bound already in the paper (Theorem 264: a damaging
cut h levels below the output has probability <= (C/m) r(m)^h, uniformly in T) is what would make the top window's height a
tight random variable rather than growing with T; that link is not proved (Theorem 264 is about the drop-rule route depth, not
about this table, and is conditional on (W')). What a proof needs: (a) bulk lemma: deficit 0 (or <= 1) for the table's cell
rule against one 3-pebble round (nine move types); (b) top lemma for a window of random height; (c) bottom lemma (finite:
levels <= 5, the forward evaluation from the level-1 NOT chain); (d) E0[n] >= cT. Still open beyond this suite: m 8 and eps 0.1
bulk, larger T, more seeds.
