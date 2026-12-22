"""(ra_speed.py) Reads and speed AT EQUAL LOSS for the arms of ra_gen.py's runs (ra_*.json given as arguments).

For each arm with a prediction: the reads the rule WITHOUT prediction needs for the same KL (and for the same energy
skipped), interpolated in log reads along the thr_* arms, and the same along the perfect-prediction arms (ora_*_w8).
Speed under the model  time per token = c + max(R * tau, rho * c):
  c   = compute of one token in the engine (measured: 13 ms, 77 tokens/s with everything in memory),
  tau = time to read one expert (0.60 ms measured in ra_gen.py; 0.33 ms = 1.44 MB at the SSD's 4.3 GB/s),
  rho = run-ahead tokens made per real token; the run-ahead uses the GPU while the real run waits for the SSD and
        costs time of its own only beyond that. An arm with rho = None is charged nothing (idealised).
"""
import sys, json
import numpy as np

C = 13.0
arms = {}; chase = {}
for path in sys.argv[1:]:
    d = json.load(open(path))
    for k, v in d.items():
        if k == "_chase": chase.update(v)
        elif not k.startswith("_"): arms[k] = v
common = None
for v in arms.values():
    s = {x["name"] for x in v["texts"]}; common = s if common is None else common & s


def stat(v):
    tx = [x for x in v["texts"] if x["name"] in common]; T = sum(x["T"] for x in tx); wt = np.array([x["T"] for x in tx], float)
    a = v["arm"]
    return dict(reads=sum(x["reads"] for x in tx) / T, energy=sum(x["energy"] for x in tx) / T / 40, kl=float((np.array([x["kl"] for x in tx]) * wt).sum() / wt.sum()),
                dnll=sum(x["dsum"] for x in tx) / sum(x["dn"] for x in tx), pred=a.get("pred", "none"), mu=a["mu"], rho=a.get("rho"), lag=a.get("lag", 0))


rows = {k: stat(v) for k, v in arms.items()}
fam = lambda pred: sorted([s for s in rows.values() if s["pred"] == pred and s["mu"] != "inf"], key=lambda s: s["reads"])


def at(family, metric, x):
    """Reads of the family at metric = x (log-linear between its arms; extrapolated from the two nearest outside the range)."""
    f = sorted(family, key=lambda s: s[metric]); xs = np.array([s[metric] for s in f]); ys = np.log([s["reads"] for s in f])
    if len(f) < 2: return float("nan"), False
    if x <= xs[0]: i = 0
    elif x >= xs[-1]: i = len(f) - 2
    else: i = int(np.searchsorted(xs, x)) - 1
    y = ys[i] + (x - xs[i]) * (ys[i + 1] - ys[i]) / (xs[i + 1] - xs[i])
    return float(np.exp(y)), bool(xs[0] <= x <= xs[-1])


none = fam("none"); ora = fam("oracle")
print(f"{len(common)} texts. Reads per token at equal loss; '*' = extrapolated beyond the measured arms.")
print(f"{'arm':18s} {'reads':>6s} {'energy':>6s} {'KL':>6s} | {'none@KL':>8s} {'perfect@KL':>10s} | {'none@en':>8s} {'perfect@en':>10s} | fewer reads than none (KL / energy)")
for k, s in sorted(rows.items(), key=lambda kv: (kv[1]["pred"], kv[1]["reads"])):
    if s["pred"] in ("none",) or s["mu"] == "inf": continue
    nk, ok1 = at(none, "kl", s["kl"]); ne, ok2 = at(none, "energy", s["energy"])
    pk, ok3 = at(ora, "kl", s["kl"]) if ora else (float("nan"), True); pe, ok4 = at(ora, "energy", s["energy"]) if ora else (float("nan"), True)
    s.update(nk=nk, ne=ne, pk=pk, pe=pe)
    print(f"{k:18s} {s['reads']:6.1f} {s['energy']:6.3f} {s['kl']:6.3f} | {nk:7.1f}{' ' if ok1 else '*'} {pk:9.1f}{' ' if ok3 else '*'} | {ne:7.1f}{' ' if ok2 else '*'} {pe:9.1f}{' ' if ok4 else '*'} | {100*(1-s['reads']/nk):5.1f}% / {100*(1-s['reads']/ne):5.1f}%")

for tau in (0.60, 0.33):
    print(f"\nspeed, c = {C:g} ms a token, tau = {tau} ms an expert (run-ahead is free while rho <= R * tau / c)")
    print(f"{'arm':18s} {'rho':>5s} {'free rho':>8s} {'ms/token':>9s} {'tok/s':>6s} | none at equal KL: {'ms':>6s} {'tok/s':>6s} {'gain':>6s} | perfect, free, at equal KL: {'tok/s':>6s} {'gain':>6s}")
    for k, s in sorted(rows.items(), key=lambda kv: (kv[1]["pred"], kv[1]["reads"])):
        if "nk" not in s: continue
        rho = s["rho"] or 0.0
        ms = C + max(s["reads"] * tau, rho * C); msn = C + s["nk"] * tau; msp = C + s["pk"] * tau
        print(f"{k:18s} {rho:5.2f} {s['reads']*tau/C:8.2f} {ms:9.1f} {1000/ms:6.1f} | {'':17s} {msn:6.1f} {1000/msn:6.1f} {msn/ms:5.2f}x | {'':26s} {1000/msp:6.1f} {msn/msp:5.2f}x")
