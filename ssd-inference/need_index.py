"""(need_index.py) Check of Theorem 1 of io-theory/need-index.pdf on the recorded routing: the possession value D
(backward recursion D_t = max(0, min(mu p_{t+1} + D_{t+1}, 1) - nu), p = 0 where the expert is not named) used as the
index: read an absent named expert iff mu p + D > 1; with a hard capacity, evict the held expert of least D.
No training. Same held-out texts and costs as surr.py (cost = reads + mu * energy skipped per token)."""
import numpy as np, json
from collections import OrderedDict
OUT = "/Users/you/locals/results/ssd-research"; K, E, CAP = 8, 256, 26
z = np.load(OUT + "/trace.npz"); names = [k[:-7] for k in z.files if k.endswith("/logits")]; TEST = names[1::2]
def prep(n):
    lg = z[n + "/logits"].astype(np.float32); g = np.exp(lg - lg.max(-1, keepdims=True)); g /= g.sum(-1, keepdims=True)
    top = np.argsort(-g, axis=-1)[..., :K]; w = np.take_along_axis(g, top, -1); w /= w.sum(-1, keepdims=True)
    p = w * w / (w * w).sum(-1, keepdims=True); P = np.zeros(g.shape, np.float32); np.put_along_axis(P, top, p.astype(np.float32), -1)
    return top, p, P
DATA = {n: prep(n) for n in TEST}
def run(mu, nu, horizon=None):
    reads = 0; energy = 0.0; tot = 0
    for n in TEST:
        top, p, P = DATA[n]; T = top.shape[0]; tot += T
        for i in range(40):
            Pi = P[:, i]; D = np.zeros((T + 1, E), np.float32)
            if horizon is None:
                for t in range(T - 1, -1, -1):
                    nxt = np.minimum(mu * Pi[t + 1] + D[t + 1], 1.0) if t + 1 < T else D[t + 1]
                    D[t] = np.maximum(0.0, np.where((Pi[t + 1] > 0) if t + 1 < T else False, nxt, D[t + 1]) - nu)
            else:                                  # the same from the next `horizon` tokens only
                for t in range(T):
                    d = np.zeros(E, np.float32)
                    for u in range(min(t + horizon, T - 1), t, -1):
                        d = np.maximum(0.0, np.where(Pi[u] > 0, np.minimum(mu * Pi[u] + d, 1.0), d) - nu)
                    D[t] = d
            mem = {}
            for t in range(T):
                tr = top[t, i].tolist(); fetch = []; anyk = False
                for j in range(K):
                    e = tr[j]
                    if e in mem: anyk = True
                    elif mu * p[t, i, j] + D[t, e] > 1.0: fetch.append(e); anyk = True
                    else: energy += p[t, i, j]
                if not anyk:
                    j = int(np.argmax(p[t, i])); fetch.append(tr[j]); energy -= p[t, i, j]
                for e in fetch: mem[e] = 1
                reads += len(fetch)
                if horizon is None:
                    for e in [e for e in mem if D[t, e] <= 0 and e not in tr]: del mem[e]          # worth nothing: dropped (only when the whole future is seen)
                while len(mem) > CAP:
                    cand = [e for e in mem if e not in tr]
                    if not cand: break
                    del mem[min(cand, key=lambda e: D[t, e])]
    return dict(mu=mu, nu=nu, horizon=horizon, reads=reads / tot, energy=energy / tot / 40, cost=reads / tot + mu * energy / tot)
res = []
for mu in (5.0, 8.0, 12.0):
    best = min((run(mu, nu) for nu in (0.01, 0.02, 0.04, 0.08)), key=lambda r: r["cost"]); res.append(best)
    h8 = run(mu, best["nu"], 8); res.append(h8)
    print(f"mu {mu:g}: index D, whole future: {best['reads']:.1f} reads, energy {best['energy']:.3f}, cost {best['cost']:.1f} (nu {best['nu']}); from the next 8 tokens only: cost {h8['cost']:.1f}", flush=True)
json.dump(res, open(OUT + "/need_index.json", "w"), indent=1, default=float)
