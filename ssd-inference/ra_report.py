"""Collect the arms of ra_gen.py's runs (ra_*.json given as arguments) into one table, and compare the rules at equal loss.
Paired differences use the texts the runs share."""
import sys, json
import numpy as np

arms = {}
for path in sys.argv[1:]:
    d = json.load(open(path))
    for k, v in d.items():
        if not k.startswith("_"): arms[k] = v
        elif k == "_draft": draft = v


def stat(v, names=None):
    tx = [x for x in v["texts"] if names is None or x["name"] in names]
    T = sum(x["T"] for x in tx); sums = np.array([x["dsum"] for x in tx]); lens = np.array([x["dn"] for x in tx], float)
    m = sums.sum() / lens.sum(); se = np.sqrt(len(lens) / max(len(lens) - 1, 1) * ((sums - m * lens) ** 2).sum()) / lens.sum()
    kls = np.array([x["kl"] for x in tx]); wt = np.array([x["T"] for x in tx], float); kl = (kls * wt).sum() / wt.sum()
    kse = np.sqrt(len(kls) / max(len(kls) - 1, 1) * (((kls - kl) * wt) ** 2).sum()) / wt.sum()
    return dict(reads=sum(x["reads"] for x in tx) / T, energy=sum(x["energy"] for x in tx) / T / 40, dnll=m, se=se, kl=kl, kse=kse, agree=(np.array([x["agree"] for x in tx]) * wt).sum() / wt.sum(), T=T, n=len(tx))


common = None
for v in arms.values():
    s = {x["name"] for x in v["texts"]}; common = s if common is None else common & s
print(f"{len(arms)} arms; texts in all of them: {len(common)}")
print(f"{'arm':26s} {'reads':>6s} {'energy':>6s} {'log-loss +':>18s} {'KL':>16s} {'top token':>9s}  tokens")
rows = {}
for k, v in arms.items():
    s = stat(v, common); rows[k] = s
    print(f"{k:26s} {s['reads']:6.1f} {s['energy']:6.3f} {s['dnll']:+8.4f} +- {s['se']:.4f} {s['kl']:8.4f} +- {s['kse']:.4f} {100*s['agree']:8.1f}%  {s['T']}")

# reads at equal loss: interpolate each family (same name up to the mu value) in log reads against KL and against log-loss
fam = {}
for k, s in rows.items():
    import re
    f = re.sub(r"mu[\d.]+", "mu*", k)
    if s["reads"] < 95: fam.setdefault(f, []).append(s)
print("\nreads per token at equal loss (interpolated within a family of arms; '-' outside its range)")
for metric, targets in (("kl", (0.05, 0.08, 0.12, 0.18)), ("dnll", (0.01, 0.02, 0.035, 0.05)), ("energy", (0.05, 0.08, 0.12))):
    print(f"  by {metric}: " + "  ".join(f"{t:>7g}" for t in targets))
    for f, lst in fam.items():
        if len(lst) < 2: continue
        lst = sorted(lst, key=lambda s: s[metric]); xs = np.array([s[metric] for s in lst]); ys = np.log([s["reads"] for s in lst])
        cells = [f"{np.exp(np.interp(t, xs, ys)):7.1f}" if xs[0] <= t <= xs[-1] else "      -" for t in targets]
        print(f"    {f:24s} " + "  ".join(cells))
