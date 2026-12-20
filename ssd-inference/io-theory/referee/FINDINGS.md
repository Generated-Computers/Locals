# Referee pass on moe-io.tex (automated, 2026-12-11) and what was done

An independent agent was told to find errors. It read the note, brute-forced small instances (550 reading
instances for the blocks theorem, 800 generation instances for the floor), simulated the random-function game, checked the
power-law formula by quadrature and sampling, and recomputed the tables from the trace with its own code (scripts in this folder).

Verdict: no theorem false in its main claim. Findings and dispositions:

| Finding | Disposition |
|---|---|
| Time lemma: upper bound needs a cell's fetches issued as one queue (C >= k); "factor two" is really 2 + lambda/max(tau, phi), about 2.4; tau was worded "application-free" | Lemma restated with the assumption; factor corrected; wording fixed; time is now stated for generation only |
| Blocks theorem: correct; brute force found no violation; the factor 1/2 cannot be dropped (instance with optimum 21, sum 22) | Noted in the remark |
| Remark "longer blocks never cost more" is false in general (true along multiples of A) | Remark corrected |
| Remark (iii): bound empty when C >= u'(b_i), not u(b_i); abstract's "tends to two" too strong | Corrected |
| Table 1 at A = 512: the bound u([T]) of the reading theorem is the larger one (factor 1.74, not 2.14) | Said in the caption |
| Floor theorem: airtight with free order inside a cell; never above the optimum on 800 instances, equal in 443 | No change |
| LRU proposition: "never evicts an item of the current cell" false for an arbitrary order inside the cell (counterexample with k = C = 2); the bound itself is correct | LRU now defined to apply the cell's present items first; proof adjusted |
| Thresholds: theta = infinity when c >= E gamma; S > 0 needed; the conditional version needs conditional hazard rates nonincreasing | Added |
| Power-law theorem: algebra and formula confirmed for alpha below, at and above 1; mixing "drop at once" with one holding time beats the constant below occupancy o(h*) (about 2.2 to 2.6 for alpha <= 1) | New remark; the smallest cache of the trace lies in that range |
| Random-function theorem: counting and probability bound correct; tight for B <= V + 1 | No change |
| Table 2: furthest-next-use and LRU columns were rounded from percentages; "best blind rule" ignored the holding of last uses | Columns replaced by exact values; ratios and "2 to 10% below LRU" updated |
| "Hazard rate decreases up to sampling noise" false (one text has period 58) | Sentence replaced |
| "Within a tenth of the best eviction": floor is 6 to 11% below furthest-next-use | Wording changed in abstract and text |
| Trace: 34.6% of cells have a tie between the 8th and 9th stored score (float16); entries move by at most 0.2 with another tie rule | Stated in the measurements section |
| Table 3 caption: rho(8) = 155, rho(256) = 22.3; source texts not stated; table never cited | Fixed and cited |
| Units: 1.38 MB against 0.46 GB per token; 14.1 GB | Expert sizes stated (1.38 / 1.51 MB, 1.44 average); 14.8 GB and 0.25 GB |

Not checked by the referee: the guessers table and the constants (need the model or the SSD); which expert the model itself
picked in tied cells; the cited papers' statements (no network); the built PDF's numbering.
