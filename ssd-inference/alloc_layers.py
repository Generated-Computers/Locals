"""(alloc_layers.py) EXACT: the same total memory, split unevenly across the 40 layers. Each layer's reads as a function of
its share are measured on half the texts (eviction: recency and frequency, lambda 0.05); the split that minimises total
reads is found greedily (marginal gains); it is judged on the other half. CPU only, recorded routing (trace.npz)."""
import numpy as np, json, time
OUT = "/Users/you/locals/results/ssd-research"; K, E, LAM = 8, 256, 0.05
z = np.load(OUT + "/trace.npz"); names = [k[:-7] for k in z.files if k.endswith("/logits")]
GRID = [8, 12, 16, 20, 26, 32, 40, 51, 64, 77, 90, 102, 128, 160]
half = {0: names[0::2], 1: names[1::2]}
miss = np.zeros((2, 40, len(GRID))); toks = np.zeros(2); t0 = time.time()
for h in (0, 1):
    for n in half[h]:
        lg = z[n + "/logits"].astype(np.float32); T = lg.shape[0]; toks[h] += T
        top = np.argsort(-lg, axis=-1)[..., :K]
        for i in range(40):
            ti = top[:, i]
            for ci, c in enumerate(GRID):
                cached = np.zeros(E, bool); last = np.full(E, -1e9); crf = np.zeros(E); m = 0
                for t in range(T):
                    tr = ti[t]; m += int((~cached[tr]).sum()); cached[tr] = True
                    crf[tr] = crf[tr] * np.exp2(-LAM * (t - last[tr])) + 1.0; last[tr] = t
                    over = int(cached.sum()) - c
                    if over > 0:
                        cand = np.where(cached)[0]; cand = cand[~np.isin(cand, tr)]
                        sc = crf[cand] * np.exp2(-LAM * (t - last[cand])); cached[cand[np.argpartition(sc, over - 1)[:over]]] = False
                miss[h, i, ci] += m
        print(n, f"{time.time()-t0:.0f}s", flush=True)
rate = miss / toks[:, None, None]                         # reads per token of each layer at each share
def curve(h, i, c): return float(np.interp(c, GRID, rate[h, i]))
res = {}
for per in (26, 51, 77):
    budget = per * 40; out = {}
    for fit, judge in ((0, 1), (1, 0)):
        alloc = np.full(40, 8)
        while alloc.sum() < budget:
            gains = [curve(fit, i, alloc[i]) - curve(fit, i, alloc[i] + 1) if alloc[i] < 160 else -1 for i in range(40)]
            alloc[int(np.argmax(gains))] += 1
        out[judge] = (sum(curve(judge, i, per) for i in range(40)), sum(curve(judge, i, alloc[i]) for i in range(40)), alloc.tolist())
    u = np.mean([out[j][0] for j in out]); a = np.mean([out[j][1] for j in out])
    res[per] = dict(uniform=u, split=a, alloc=out[1][2])
    print(f"memory {per} per layer on average: equal shares {u:.1f} reads a token, split by measured curves {a:.1f} ({100*(a/u-1):+.1f}%); shares by layer: {out[1][2]}", flush=True)
json.dump(res, open(OUT + "/alloc_layers.json", "w"), indent=1); np.save(OUT + "/alloc_layers_curves.npy", rate)
