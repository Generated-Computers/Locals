# Second referee pass (section 8 of moe-io.tex, automated, 2026-12-11/12) and what was done

The referee read the section and what it depends on, brute-forced the floor with skipping on 343,822 small instance-and-price
pairs (it never exceeded the optimum and equalled it in 48 to 70% of cases), enumerated the myopic rule on 20,000 random cells,
and recomputed the tables from the saved data with its own code (scripts in this folder).

Verdict: Proposition (rate-distortion), the orthogonality lemma and the floor with skipping are correct as mathematics, and
nearly every number reproduced. The errors were in what the text drew from them.

| Finding | Disposition |
|---|---|
| The conclusion "we therefore expect the target to be out of reach" did not follow: the floor does not exclude 10 fetches (it only needs about 0.10 of the energy skipped); what separates the rules from it is foresight | Conclusion withdrawn. A schedule planned with foresight was run on the model (`plan_eval.py`); the final subsection now states what is measured and what the floor excludes |
| "Six ways of lowering it failed": re-reading on doubt and ski rental were never run on the model | Reworded: five variants run; two named as not run |
| R_C was defined over schedules that may see the future; skip schedules were not soft schedules | Definitions rewritten: soft schedules of two kinds (replacing, skipping), non-anticipating or with foresight; two functions R_C and its version with foresight |
| "Measure one curve of it": the table is one rule, an upper bound | Reworded |
| Convexity is of the randomised function (lower convex envelope); the mixing fraction clashed with the multiplier mu | Reworded |
| Myopic rule: "the fetches of the cell" is the least number the cell needs; the regret is a surrogate | Reworded |
| Lemma's consequence needs every expert whose coefficient changes to be in the span; measured rho^2 used only ranks 9 to 32 | Lemma restated with the exact output written out; re-measured against all 31 other experts (0.016 to 0.074 beyond the first layer, 0.07 to 0.37 in it) |
| Cosine is a signed mean; rho^2 range was for three ranks only; norms are not equal (the eighth output has 0.63 of the first's norm); 24 random directions explain 0.012 | All stated |
| Floor proof: moment undefined when a cell skips everything; why a skipped-then-applied use costs a fetch; charges disjoint; open loop | Proof rewritten with the moment after mix(n); each point stated; open-loop limitation stated |
| Standard errors treated tokens as independent | Large run repeated with per-token losses saved; errors now over the 44 texts: 0.004, 0.005, 0.009, 0.016 (the last two were 0.006 and 0.008) |
| KL at bias 1.0 is 0.337; caption silent on the first 16 positions and on the omitted delay | Fixed |
| "About ten times less divergence in the last ten layers than in the first" is not in the data (ratio 3.4 over ten layers) | Replaced by the three measured figures |
| Rule row "67" should be 68; fifth measured point not listed; ski-rental variants with forgetting not described | Fixed; described |
| "Certifies itself", "about half", "bounds ... to a factor of two" | Reworded: a usable sign, not a proof; half to two thirds; not run |
| Abstract: "one trace of 8,061 tokens" no longer true; "show" should be "measure" | Fixed |
| Open problems did not mention the section's own questions | Two items added |

Not checked by the referee: the model runs themselves (reads, energy, the exact path), the distributions behind per-layer means,
the attribution to Skliar et al., any time figure.

New after the referee: the foresight experiment (table of planned schedules) and the per-text error bars. These were not refereed.
