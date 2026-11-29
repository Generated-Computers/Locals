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
rows, given the computation). With four rows the theorem holds from noise 0.25 on (Lemma 168); a run for
[0.22, 0.25] was still going.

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

- A fixed distribution of hard instances does not follow from the embeddings (Remark 245).
- For all bases: no choice of norm or weights improves the chain count (the row sums of the
  powers of the kernel are exact); conditioning only on long pointers gives a relevance of about
  0.889 against 0.9 per gate; fractional moments give the same recursion.
- For the potentials of Lemma 159: potentials that are nonnegative at every state, and a density
  that may vary over the whole interval [l_4, mu_4] inside one window, are too pessimistic; narrow
  boxes of the density around its value at the start of the window work.
