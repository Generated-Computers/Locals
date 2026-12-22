"""(evict_exact.py) EXACT generation: every named expert is applied, so only the choice of what to evict is free and it
never changes the output. Closed-form eviction rules against LRU and against the best possible (furthest next use), on
the recorded routing (trace.npz: 8,061 tokens, 10 texts, 40 layers). Reads per token = misses. CPU only, nothing fitted.

  lru        least recently used
  lru2       oldest second-to-last use (LRU-2)
  lrfu L     least sum over past uses of 2^(-L * age)          (recency and frequency in one number)
  soft d,w   least S, S <- d * S + [used] + w * (router's probability of the expert at this token), every token
  score      least router probability at this token
  fnu        furthest next use (needs the future: the bound)
"""
import numpy as np, json, sys, time
OUT = "/Users/you/locals/results/ssd-research"; K, E = 8, 256
z = np.load(OUT + "/trace.npz"); names = [k[:-7] for k in z.files if k.endswith("/logits")]
CAPS = [26, 51, 77]
POL = [("lru",), ("lru2",), ("lrfu", 0.02), ("lrfu", 0.05), ("lrfu", 0.1), ("lrfu", 0.3), ("soft", 0.9, 0.0), ("soft", 0.95, 0.0), ("soft", 0.9, 1.0), ("soft", 0.9, 4.0),
       ("soft", 0.95, 4.0), ("soft", 0.8, 4.0), ("soft", 0.9, 16.0), ("score",), ("fnu",)]
res = {(c, p): 0 for c in CAPS for p in POL}; tot = 0; t0 = time.time()
for n in names:
    lg = z[n + "/logits"].astype(np.float32); T = lg.shape[0]; tot += T
    g = np.exp(lg - lg.max(-1, keepdims=True)); g /= g.sum(-1, keepdims=True)
    top = np.argsort(-g, axis=-1)[..., :K]
    for i in range(40):
        ti = top[:, i]; gi = g[:, i]
        nxt = np.full((T + 1, E), 10**9, np.int64)                      # next use at or after t
        for t in range(T - 1, -1, -1):
            nxt[t] = nxt[t + 1]; nxt[t, ti[t]] = t
        for c in CAPS:
            for p in POL:
                cached = np.zeros(E, bool); last = np.full(E, -10.0**9); prev = np.full(E, -10.0**9); crf = np.zeros(E); S = np.zeros(E); miss = 0
                kind = p[0]
                for t in range(T):
                    tr = ti[t]
                    if kind == "soft": S = p[1] * S + p[2] * gi[t]; S[tr] += 1.0
                    miss += int((~cached[tr]).sum()); cached[tr] = True
                    if kind == "lru2": prev[tr] = last[tr]
                    if kind == "lrfu": crf[tr] = crf[tr] * np.exp2(-p[1] * (t - last[tr])) + 1.0
                    last[tr] = t
                    over = int(cached.sum()) - c
                    if over > 0:
                        if kind == "lru": sc = last
                        elif kind == "lru2": sc = prev + 1e-6 * last
                        elif kind == "lrfu": sc = crf * np.exp2(-p[1] * (t - last))
                        elif kind == "soft": sc = S
                        elif kind == "score": sc = gi[t]
                        else: sc = -nxt[t + 1].astype(np.float64)
                        cand = np.where(cached)[0]; cand = cand[~np.isin(cand, tr)]
                        ev = cand[np.argpartition(sc[cand], over - 1)[:over]]; cached[ev] = False
                res[(c, p)] += miss
    print(n, f"{time.time()-t0:.0f}s", flush=True)
out = {}
for c in CAPS:
    base = res[(c, ("lru",))] / tot; print(f"memory {c} of 256: LRU {base:.1f} reads a token")
    for p in POL:
        v = res[(c, p)] / tot; out[f"{c}|{' '.join(map(str, p))}"] = v
        print(f"   {' '.join(map(str, p)):16s} {v:6.1f}  ({100*(v/base-1):+.1f}%)")
json.dump(out, open(OUT + "/evict_exact.json", "w"), indent=1)
