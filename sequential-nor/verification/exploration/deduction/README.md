# deduction/ — the existential 3-pebble game on block bases (Section "Bounded-memory deduction")

`rt4.c` is plain C (`cc -O2 -o rt4 rt4.c`). Arguments: `n0 m T eps seed` (the paper uses `n0 = 4`,
`eps = 0`). It solves the game exactly over all positions with at most two pebbles, so it is limited
to about `n <= 500` (T 40 at m 12 takes a few minutes); the closed-form modes run at T 200.

Reproducing the numbers of the section:

- Certificates (table in the section): `DROP=1 TOPK=7 ./rt4 4 12 20 0 1`, and likewise for
  m 12 T 20 seeds 2-5, T 30 seeds 2-3, T 40 seeds 1-2, m 16 T 20 and T 30 seed 1, m 8 T 40 seeds
  1, 2, 163. The line `REACH ... (max d) => R3 >= ...` is the certificate of the potential lemma.
- Hypotheses H1/H2 of the top reduction: add `DUMPB=1 DLO=<T-2>`; the line `SP:` reports `cTL`
  (c1), `cNDB` (c2; -99 means no position below the window has M(p) <= V) and the bound.
- Takeover table: `DROP=0` vs `DROP=1` with `TOPK=7` on m 8 T 40 seeds 163, 44, 71 and m 12 T 40
  seed 9; exact values with the cut held: `WL="316 317 318 319" ./rt4 4 12 40 0 9`.
- Naive-rule bottlenecks at scale: `NDBONLY=1 ./rt4 4 12 200 0 7` (one-cut losses by depth) and
  `NDB3=12 ./rt4 4 12 200 0 7` (the damage map above the worst cut).
- Drop rule at scale and the ladder check: `ORP=1 ORD=1 ./rt4 4 12 200 0 <seed>`.
- Gaps excluded by hypothesis (W): `WGAP=1 ./rt4 4 12 200 0 <seed>`.
- True-one cuts, births, defect spread and floor rises: `NDB2=1 ./rt4 4 12 200 0 <seed>`.

Negative results kept so that they are not repeated: one consistent world on the top levels (`HL`,
`HV`) turns its fault into a new free lie source with its own funnel; restricting the formula by such
a world (`RESTRICT=1`) is valid but gives R3 of 1-17 against 32-45; fixed window answer policies
(`HPOL=1` lie-first, `HPOL=2` truth-first) give values 1-5; charging line edges (`KC=1`) or a +1
re-pebble charge does not remove the naive-rule takeovers. The remaining large deficits under the
drop rule come from self-cuts (an AND lie fixes its true-zero input), see the end of the section.
