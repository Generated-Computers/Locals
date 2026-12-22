"""(multi_stream.py) EXACT generation of B requests at once from one memory of experts: do the requests share reads?
Recorded routing (trace.npz, 8,061 tokens of ten texts, joined end to end); request r reads the same sequence shifted
by r / B of its length, so the B requests are on different texts. One memory of C experts a layer for all of them,
recency-and-frequency eviction (lambda 0.05) or LRU. A step = one token of every request; a cell reads the experts its
B rows name that are absent, together. Time of a step by the law: G_B + sum over reading cells (A + Bb * n), A 0.27,
Bb 0.32 ms (records, measured); G_B the engine's step in memory: 13.0 ms for one request, 48.5 for 8 (measured, 77 and
165 tokens/s), between them interpolated. CPU only."""
import numpy as np, json
OUT = "/Users/you/locals/results/ssd-research"; K, E, A, Bb, LAM = 8, 256, 0.27, 0.32, 0.05
z = np.load(OUT + "/trace.npz"); names = [k[:-7] for k in z.files if k.endswith("/logits")]
top = np.concatenate([np.argsort(-z[n + "/logits"], axis=-1)[..., :K] for n in names]).astype(np.int16)      # (T, 40, 8)
T = top.shape[0]; res = {}
for C in (51, 77, 102):
    for B in (1, 2, 4, 8):
        G = 13.0 + (48.5 - 13.0) * (B - 1) / 7
        for pol in ("lrfu", "lru"):
            reads = 0; cells = 0
            for i in range(40):
                cached = np.zeros(E, bool); last = np.full(E, -1e9); crf = np.zeros(E)
                seqs = [np.roll(top[:, i], -(r * T // B), axis=0) for r in range(B)]
                for t in range(T):
                    tr = np.unique(np.concatenate([s[t] for s in seqs]))
                    m = int((~cached[tr]).sum()); reads += m; cells += m > 0; cached[tr] = True
                    crf[tr] = crf[tr] * np.exp2(-LAM * (t - last[tr])) + 1.0; last[tr] = t
                    over = int(cached.sum()) - C
                    if over > 0:
                        sc = crf * np.exp2(-LAM * (t - last)) if pol == "lrfu" else last
                        cand = np.where(cached)[0]; cand = cand[~np.isin(cand, tr)]
                        if len(cand) > over: cached[cand[np.argpartition(sc[cand], over - 1)[:over]]] = False
                        else: cached[cand] = False
            ms = G + (A * cells + Bb * reads) / T
            res[f"{C}|{B}|{pol}"] = dict(reads_step=reads / T, cells_step=cells / T, ms_step=ms, tok_s=1000 * B / ms, per_request=1000 / ms)
            print(f"memory {C}, {B} requests, {pol}: {reads/T:.1f} reads a step ({reads/T/B:.1f} a token), {cells/T:.1f} reading cells, step {ms:.1f} ms = {1000*B/ms:.1f} tokens/s in all, {1000/ms:.1f} a request", flush=True)
json.dump(res, open(OUT + "/multi_stream.json", "w"), indent=1)
