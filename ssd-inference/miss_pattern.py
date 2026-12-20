"""(miss_pattern.py) WHICH LAYERS OF A TOKEN MISS. From the recorded routing (trace.npz), a token at a time, memory of C
experts a layer, recency-and-frequency eviction (as prefill_union.py): the number of absent experts of every (token,
layer). Printed: reads a token, layers of a token with at least one miss. Saved: for each C the 120 consecutive tokens
(after 200 of warm-up) whose reads and missing layers are nearest the average, for waited_miss.py to replay. CPU only."""
import numpy as np, json
OUT = "/Users/you/locals/results/ssd-research"; K, E, LAM, W = 8, 256, 0.05, 120
z = np.load(OUT + "/trace.npz"); names = [k[:-7] for k in z.files if k.endswith("/logits")]
tops = {n: np.argsort(-z[n + "/logits"], axis=-1)[..., :K] for n in names}
res = {}; save = {}
for C in (26, 51, 77, 102):
    per = {}
    for n, top in tops.items():
        T = len(top); M = np.zeros((T, 40), np.int8)
        for i in range(40):
            cached = np.zeros(E, bool); last = np.full(E, -1e9); crf = np.zeros(E)
            for t in range(T):
                tr = top[t, i]; M[t, i] = int((~cached[tr]).sum()); cached[tr] = True
                crf[tr] = crf[tr] * np.exp2(-LAM * (t - last[tr])) + 1.0; last[tr] = t
                over = int(cached.sum()) - C
                if over > 0:
                    sc = crf * np.exp2(-LAM * (t - last)); cand = np.where(cached)[0]; cand = cand[~np.isin(cand, tr)]
                    cached[cand[np.argpartition(sc[cand], over - 1)[:over]]] = False
        per[n] = M
    allm = np.concatenate(list(per.values())); reads = allm.sum(1).mean(); cells = (allm > 0).sum(1).mean()
    hist = np.bincount(allm.ravel(), minlength=9) / allm.size
    best = None
    for n, M in per.items():
        for s in range(200, len(M) - W, 20):
            w = M[s: s + W]; d = abs(w.sum(1).mean() - reads) / reads + abs((w > 0).sum(1).mean() - cells) / cells
            if best is None or d < best[0]: best = (d, n, s)
    _, n, s = best; w = per[n][s: s + W]; save[str(C)] = w
    res[C] = dict(reads=float(reads), missing_layers=float(cells), hist=hist.round(4).tolist(), window=[n, s], window_reads=float(w.sum(1).mean()), window_missing_layers=float((w > 0).sum(1).mean()))
    print(f"memory {C}: {reads:.1f} reads a token in {cells:.1f} of 40 layers ({40-cells:.1f} layers without a miss); absent experts a layer: {hist.round(3).tolist()}; window {n}@{s}: {w.sum(1).mean():.1f} reads, {(w>0).sum(1).mean():.1f} layers", flush=True)
np.savez(OUT + "/miss_pattern.npz", **save); json.dump(res, open(OUT + "/miss_pattern.json", "w"), indent=1)
