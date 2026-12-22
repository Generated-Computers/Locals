# deduction/ — the existential 3-pebble game on block bases (Section "Bounded-memory deduction")

Files:

- `rt4.c` — exact game values, route depths with the naive and the drop rule, the windowed
  potential and its certificate, and the closed-form statistics of the section.
- `rt5.c` — `rt4.c` plus the route table of one lie and one cut (Definition 266), the exact bottom
  window, and the diagnostics of Subsections 22.5-22.6. With `SELF` unset it behaves as `rt4.c`.
- `runk.sh` — the certificates of Table 3 (route table with exact windows); `runu.sh` — fractional
  line charges (a variant that fails).
- `NOTES.md` — the research notes of all eighteen passes over the lower bound (2026-12-03 to
  2026-12-16): what was proved, every approach that failed and why, and the numbers. Section 22 of
  the paper is their summary. The other programs named in the notes were scratch tools and are not
  kept.

Both programs are plain C (`cc -O2 -o rt4 rt4.c`, `cc -O2 -o rt5 rt5.c`). Arguments:
`n0 m T eps seed` (the paper uses `n0 = 4`, `eps = 0`). They solve the game exactly over all
positions with at most two pebbles, so they are limited to about `n <= 500` (T 40 at m 12 takes one
to four minutes, a few megabytes); the closed-form modes of `rt4.c` run at T 200.

Reproducing the numbers of the section:

- Certificates of the drop rule (first column of Table 3): `DROP=1 TOPK=7 ./rt4 4 12 20 0 1`, and
  likewise for the other sixteen instances (m 12 T 20 seeds 1-5, T 30 seeds 2-3, T 40 seeds 1, 2, 9;
  m 16 T 20 and T 30 seed 1; m 8 T 40 seeds 1, 2, 44, 71, 163). The line
  `REACH ... (max d) => R3 >= ...` is the certificate of the potential lemma.
- Route table, top window 7 (second column of Table 3): `K=7 ./runk.sh "12 20 1" "12 20 2" ...`.
- Route table with exact windows 13 + 5 (third column): `K=13 BK=5 ./runk.sh "12 20 1" ...`;
  seed 71 with the taller window: `K=17 BK=5 ./runk.sh "8 40 71"` (deficit 0, R3 >= 25).
- Moves of the table (Table 2): `SELF` is a bit mask (1 self-cut, 2 OR truth branch, 4 blocked OR
  option, 8 AND clamp, 16 up, 32 joint, 64 co-input, 128 bottleneck, 256 two lies), `ETC` the swap
  charge: columns `SELF=0`, `127`, `255`, `511` with `ETC=0`, and `SELF=511 ETC=1`, each with
  `UN=1 KC=0 DROP=1 TOPK=7`.
- The real bottleneck of m 8 T 40 seed 71: `WDUMP="20 40" SELF=511 ETC=1 DROP=1 ./rt5 4 8 40 0 71`
  (exact single-lie values against the table by block); the cell with the large error:
  `ETRACE="247 238" SELF=511 ETC=1 DROP=1 ./rt5 4 8 40 0 71`.
- Fractional line charges: `./runu.sh 2 1 2 4 8 40 0 71` (and `3 1 3`, `4 1 4`).
- Letting the top window raise Phi: `TS=1 K=13 ./runk.sh ...`.
- Hypotheses H1/H2 of the top reduction: add `DUMPB=1 DLO=<T-2>`; the line `SP:` reports `cTL`
  (c1), `cNDB` (c2; -99 means no position below the window has M(p) <= V) and the bound.
- Takeover table (Table 1): `DROP=0` vs `DROP=1` with `TOPK=7` on m 8 T 40 seeds 163, 44, 71 and
  m 12 T 40 seed 9; exact values with the cut held: `WL="316 317 318 319" ./rt4 4 12 40 0 9`.
- Naive-rule bottlenecks at scale: `NDBONLY=1 ./rt4 4 12 200 0 7` (one-cut losses by depth) and
  `NDB3=12 ./rt4 4 12 200 0 7` (the damage map above the worst cut).
- Drop rule at scale and the ladder check: `ORP=1 ORD=1 ./rt4 4 12 200 0 <seed>`.
- Gaps excluded by hypothesis (W): `WGAP=1 ./rt4 4 12 200 0 <seed>`.
- True-one cuts, births, defect spread and floor rises: `NDB2=1 ./rt4 4 12 200 0 <seed>`.

Negative results kept so that they are not repeated (Subsection 22.8 and `NOTES.md` have the
full list): one consistent world on the top levels (`HL`, `HV`) turns its fault into a new free lie
source with its own funnel; restricting the formula by such a world (`RESTRICT=1`) is valid but gives
R3 of 1-17 against 32-45; fixed window answer policies (`HPOL=1` lie-first, `HPOL=2` truth-first)
give values 1-5; charging line edges (`KC=1`, or fractions with `UN`) fails because Spoiler crosses
long runs of the line by binary search; a top window that may raise Phi (`TOPSET=1`) gains at most
one and adds deficits near the output.
