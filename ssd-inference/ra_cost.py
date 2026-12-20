"""Compare arms of ra_gen.py's runs (ra_*.json given as arguments) on the texts they share.
For each arm: reads per token, energy skipped per cell, the combined cost the rule minimises (reads + mu * energy
skipped per token), log-loss increase +- SE over texts, KL. For each mu: the share of the foresight gain an arm
realises, (cost without prediction - cost of the arm) / (cost without prediction - cost with the perfect prediction).
Time per token under the model  c + max(R * tau, rho * c):  c = compute of a token (engine, measured: 13 ms),
tau = one expert read (measured in ra_gen.py: 0.60 ms), rho = run-ahead tokens made per real token (0 if none).
"""
import sys, json, re
import numpy as np

C_MS = 13.0; TAU_MS = 0.60
arms = {}; chase = {}
for path in sys.argv[1:]:
    d = json.load(open(path))
    for k, v in d.items():
        if k == "_chase": chase.update(v)
        elif not k.startswith("_"): arms[k] = v

common = None
for v in arms.values():
    s = {x["name"] for x in v["texts"]}; common = s if common is None else common & s
print(f"{len(arms)} arms on the {len(common)} texts they share")


def stat(v):
    tx = [x for x in v["texts"] if x["name"] in common]
    T = sum(x["T"] for x in tx); sums = np.array([x["dsum"] for x in tx]); lens = np.array([x["dn"] for x in tx], float)
    m = sums.sum() / lens.sum(); se = np.sqrt(len(lens) / max(len(lens) - 1, 1) * ((sums - m * lens) ** 2).sum()) / lens.sum()
    wt = np.array([x["T"] for x in tx], float); kls = np.array([x["kl"] for x in tx]); kl = (kls * wt).sum() / wt.sum()
    kse = np.sqrt(len(kls) / max(len(kls) - 1, 1) * (((kls - kl) * wt) ** 2).sum()) / wt.sum()
    a = v["arm"]; mu = float("inf") if a["mu"] == "inf" else float(a["mu"])
    reads = sum(x["reads"] for x in tx) / T; en = sum(x["energy"] for x in tx) / T
    per = {x["name"]: (x["reads"] + (mu if mu < 1e9 else 0) * x["energy"]) / x["T"] for x in tx}
    return dict(reads=reads, energy=en / 40, cost=reads + (mu * en if mu < 1e9 else 0), dnll=m, se=se, kl=kl, kse=kse, mu=mu, pred=a.get("pred", "none"), w=a.get("w", 0),
                rho=a.get("rho", 0.0), lag=a.get("lag", 0), T=T, per=per, agree=(np.array([x["agree"] for x in tx]) * wt).sum() / wt.sum())


rows = {k: stat(v) for k, v in arms.items()}
print(f"{'arm':20s} {'reads':>6s} {'energy':>6s} {'cost':>6s} {'log-loss +':>18s} {'KL':>16s} {'top':>6s} {'ms/token':>8s} {'tok/s':>6s}")
for k, s in sorted(rows.items(), key=lambda kv: (kv[1]["mu"], kv[1]["pred"], kv[0])):
    ms = C_MS + max(s["reads"] * TAU_MS, s["rho"] * C_MS)
    print(f"{k:20s} {s['reads']:6.1f} {s['energy']:6.3f} {s['cost']:6.1f} {s['dnll']:+8.4f} +- {s['se']:.4f} {s['kl']:8.4f} +- {s['kse']:.4f} {100*s['agree']:5.1f}% {ms:8.1f} {1000/ms:6.1f}")

print("\nshare of the foresight gain realised, by mu (cost without prediction -> with the perfect prediction of 8 tokens); +- SE over texts")
for mu in sorted({s["mu"] for s in rows.values() if s["mu"] < 1e9}):
    none = [s for s in rows.values() if s["mu"] == mu and s["pred"] == "none"]
    ora = [s for s in rows.values() if s["mu"] == mu and s["pred"] == "oracle" and s["w"] == 8]
    if not none: continue
    n = none[0]; line = f"  mu {mu:g}: none {n['cost']:.1f}"
    if ora: line += f", perfect {ora[0]['cost']:.1f}"
    print(line)
    for k, s in rows.items():
        if s["mu"] != mu or s["pred"] in ("none", "oracle"): continue
        d = np.array([n["per"][t] - s["per"][t] for t in common])
        extra = ""
        if ora:
            g = n["cost"] - ora[0]["cost"]; extra = f" = {100*(n['cost']-s['cost'])/g:5.1f}% of the gain"
        print(f"     {k:20s} cost {s['cost']:6.1f}  (per text: lower by {d.mean():+.1f} +- {d.std(ddof=1)/np.sqrt(len(d)):.1f}){extra}"
              + (f"   guess right {100*chase[k]['right']:.0f}%, mean lookahead {chase[k]['lead']:.2f}" if k in chase else ""))
