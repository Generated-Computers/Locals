"""(evict_hazard.py) EXACT eviction by estimated hazard. Theory (arXiv 2412.00279): for gaps of decreasing hazard the best
rule from the past keeps an item while its hazard is above a threshold. Closed form here: each expert's gaps between
uses are modelled as Lomax, P(gap > x) = (1 + x/s)^(-alpha), alpha estimated online from the expert's own past gaps by
the closed-form maximum-likelihood formula, shrunk toward a common alpha0 with weight n0:
    alpha = (n + n0) / (sum over past gaps of log(1 + g/s) + n0 / alpha0)
"inst": evict the least hazard alpha / (s + age).  "win W": evict the least chance of a use within W tokens,
1 - ((s + age) / (s + age + W))^alpha.  n0 = inf gives one alpha for all experts, which is LRU.
Recorded routing (trace.npz), reads per token, CPU only, nothing fitted offline."""
import numpy as np, json, time
OUT = "/Users/you/locals/results/ssd-research"; K, E = 8, 256
z = np.load(OUT + "/trace.npz"); names = [k[:-7] for k in z.files if k.endswith("/logits")]
CAPS = [26, 51, 77]
POL = [("inst", 1.0, 2.0), ("inst", 1.0, 8.0), ("inst", 4.0, 2.0), ("inst", 4.0, 8.0), ("win", 1.0, 2.0, 16), ("win", 4.0, 2.0, 16), ("win", 4.0, 8.0, 64), ("win", 1.0, 2.0, 4),
       ("lrfu", 0.05), ("lru",)]
A0 = 0.7
res = {(c, p): 0 for c in CAPS for p in POL}; tot = 0; t0 = time.time()
for n in names:
    lg = z[n + "/logits"].astype(np.float32); T = lg.shape[0]; tot += T
    top = np.argsort(-lg, axis=-1)[..., :K]
    for i in range(40):
        ti = top[:, i]
        for c in CAPS:
            for p in POL:
                kind = p[0]; cached = np.zeros(E, bool); last = np.full(E, -1e9); crf = np.zeros(E); cnt = np.zeros(E); slog = np.zeros(E); miss = 0
                s = p[1] if kind in ("inst", "win") else 1.0; n0 = p[2] if kind in ("inst", "win") else 0.0
                for t in range(T):
                    tr = ti[t]; miss += int((~cached[tr]).sum()); cached[tr] = True
                    if kind in ("inst", "win"):
                        seen = last[tr] > -1e8; e = tr[seen]
                        cnt[e] += 1; slog[e] += np.log1p((t - last[e]) / s)
                    elif kind == "lrfu": crf[tr] = crf[tr] * np.exp2(-p[1] * (t - last[tr])) + 1.0
                    last[tr] = t
                    over = int(cached.sum()) - c
                    if over > 0:
                        cand = np.where(cached)[0]; cand = cand[~np.isin(cand, tr)]; age = t - last[cand]
                        if kind == "lru": sc = -age
                        elif kind == "lrfu": sc = crf[cand] * np.exp2(-p[1] * age)
                        else:
                            al = (cnt[cand] + n0) / (slog[cand] + n0 / A0)
                            sc = al / (s + age) if kind == "inst" else 1.0 - ((s + age) / (s + age + p[3])) ** al
                        cached[cand[np.argpartition(sc, over - 1)[:over]]] = False
                res[(c, p)] += miss
    print(n, f"{time.time()-t0:.0f}s", flush=True)
out = {}
for c in CAPS:
    base = res[(c, ("lru",))] / tot; print(f"memory {c} of 256: LRU {base:.1f} reads a token")
    for p in POL:
        v = res[(c, p)] / tot; out[f"{c}|{' '.join(map(str, p))}"] = v; print(f"   {' '.join(map(str, p)):20s} {v:6.1f}  ({100*(v/base-1):+.1f}%)")
json.dump(out, open(OUT + "/evict_hazard.json", "w"), indent=1)
