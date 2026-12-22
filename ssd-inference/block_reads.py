"""(block_reads.py) READS A TOKEN WHEN SEVERAL TOKENS ARE KNOWN AT ONCE. Published systems (Expert Tiering on Unified
Memory, Memory-Sovereign Inference) check drafted tokens exactly, several in one pass. A pass over W known tokens can go
layer by layer and read each absent expert once for all W (the prompt's rule, REPORT 17.6). From the recorded routing
(trace.npz), blocks of W consecutive tokens, memory of C experts a layer, recency-and-frequency eviction between blocks:
reads a token, and the floor max(13 ms, 0.32 ms x reads) for a token when every drafted token is accepted (a ceiling for
drafts: rejected tokens add reads). CPU only."""
import numpy as np, json
OUT = "/Users/you/locals/results/ssd-research"; K, E, LAM = 8, 256, 0.05
z = np.load(OUT + "/trace.npz"); names = [k[:-7] for k in z.files if k.endswith("/logits")]
tops = {n: np.argsort(-z[n + "/logits"], axis=-1)[..., :K] for n in names}; res = {}
for C in (26, 51, 77, 102):
    for W in (1, 2, 3, 4, 6, 8, 16):
        reads = 0; toks = 0; cells = 0
        for n, top in tops.items():
            T = len(top); toks += T
            for i in range(40):
                cached = np.zeros(E, bool); last = np.full(E, -1e9); crf = np.zeros(E)
                for s in range(0, T, W):
                    blk = top[s: s + W, i]; u = np.unique(blk); m = int((~cached[u]).sum()); reads += m; cells += m > 0; cached[u] = True
                    for j, tr in enumerate(blk):
                        t = s + j; crf[tr] = crf[tr] * np.exp2(-LAM * (t - last[tr])) + 1.0; last[tr] = t
                    t = min(s + W, T) - 1; over = int(cached.sum()) - C
                    if over > 0:
                        sc = crf * np.exp2(-LAM * (t - last)); cand = np.where(cached)[0]; keep = blk[-1]; cand = cand[~np.isin(cand, keep)]
                        cached[cand[np.argpartition(sc[cand], over - 1)[:over]]] = False
        r = reads / toks; res[f"{C}/{W}"] = dict(reads=r, missing_layers=cells / toks, floor_ms=max(13.0, 0.32 * r))
        print(f"memory {C:3d} block {W:2d}: {r:5.1f} reads a token, {cells/toks:5.1f} layer passes with a miss a token, floor {max(13.0, 0.32*r):.1f} ms = {1e3/max(13.0, 0.32*r):.0f} tokens/s", flush=True)
json.dump(res, open(OUT + "/block_reads.json", "w"), indent=1)
