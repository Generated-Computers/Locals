"""A floor for schedules that may leave experts unread (drop them): for every such schedule with room for C experts,
   reads + mu * (energy of the unread contributions) >= sum over experts of a two-state shortest path - nu * C * T
for every price nu of holding and mu of energy (weak duality). Energy of an unread expert with weight w in its cell:
w^2 / (sum of the cell's eight w^2), which is the relative change of the layer's routed output when experts' outputs
are orthogonal with equal norms. Open loop: the routing is that of the exact model (trace.npz).
Also the simple rule (drop a missing expert whose weight is below theta, LRU) on the same data."""
import numpy as np, json, sys, time
from collections import OrderedDict
OUT = "/Users/you/locals/results/ssd-research"
z = np.load(OUT + "/trace.npz")
order = ["legal_license","chat_explain","python_stdlib","chat_russian","man_tar","chat_code","json_config","markdown_readme","chat_json","c_code"]
NL, E, K = 40, 256, 8
CAP = 26; C = CAP * NL
items, times, pen = [], [], []; t0 = 0; cells = []
for n in order:
    lg = z[n + "/logits"].astype(np.float64); T = lg.shape[0]
    top = np.argsort(-lg, axis=-1)[..., :K]
    g = np.take_along_axis(lg, top, -1); g = np.exp(g - g.max(-1, keepdims=True)); w = g / g.sum(-1, keepdims=True)
    p = w * w / (w * w).sum(-1, keepdims=True)
    items.append((top + (np.arange(NL) * E)[None, :, None]).reshape(-1)); pen.append(p.reshape(-1)); times.append(np.repeat(np.arange(t0, t0 + T), NL * K))
    cells.append((top, w, p)); t0 += T
items, times, pen = map(np.concatenate, (items, times, pen)); NT = t0
o = np.lexsort((times, items)); it, tm, pn = items[o], times[o], pen[o]
first = np.r_[True, it[1:] != it[:-1]]
gap = np.r_[0, np.diff(tm)].astype(np.float64); gap[first] = 0.0
NU = np.array([0.0, 0.002, 0.004, 0.006, 0.008, 0.011, 0.015, 0.02, 0.03, 0.04, 0.06, 0.09, 0.14, 0.2, 0.35, 0.6, 1.0])
MUS = [0.5, 1, 2, 3, 5, 8, 12, 20, 40, 1e9]

def dual(mu):
    tot = np.zeros(len(NU)); a = b = None
    fl = first.tolist(); gl = gap.tolist(); pl = pn.tolist()
    INF = 1e18
    for i in range(len(fl)):
        if fl[i]:
            if a is not None: tot += np.minimum(a, b)
            a = np.ones(len(NU)); b = np.full(len(NU), min(mu * pl[i], INF))
        else:
            an = np.minimum(a + np.minimum(NU * gl[i], 1.0), b + 1.0)
            b = np.minimum(a, b) + mu * pl[i]; a = an
    tot += np.minimum(a, b)
    return tot - NU * C * NT

t0 = time.time(); L = {}
for mu in MUS:
    L[mu] = dual(mu); print(f"mu {mu:g}: best nu {NU[np.argmax(L[mu])]:.3f}, bound on reads + mu*energy per token: {L[mu].max()/NT:.2f}   [{time.time()-t0:.0f}s]", flush=True)
print("\nfloor: any schedule with room for %d experts whose unread contributions have mean energy at most e per cell reads at least" % C)
res = {}
for e in (0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5):
    P = e * NT * NL
    best = max((L[mu].max() - (mu * P if mu < 1e8 else (0 if e == 0 else 1e30))) for mu in MUS)
    res[e] = max(best, 0) / NT
    print(f"   e = {e:4.2f}: {res[e]:6.1f} reads per token", flush=True)

print("\nthe simple rule on the same routing (LRU, %d a layer; a missing expert is read only if its weight is at least theta)" % CAP)
for th in (0.0, 0.09, 0.10, 0.11, 0.12, 0.14, 0.17, 0.25):
    reads = 0; en = 0.0
    for (top, w, p) in cells:
        T = top.shape[0]
        for l in range(NL):
            lru = OrderedDict(); tl = top[:, l].tolist(); wl = w[:, l].tolist(); plv = p[:, l].tolist()
            for t in range(T):
                fetch = []
                for j in range(K):
                    e_ = tl[t][j]
                    if e_ in lru: lru.move_to_end(e_)
                    elif wl[t][j] >= th or (j == 0): fetch.append(e_)
                    else: en += plv[t][j]
                for e_ in fetch: lru[e_] = 1; reads += 1
                while len(lru) > CAP: lru.popitem(last=False)
    res[f"rule_{th}"] = (reads / NT, en / NT / NL)
    print(f"   theta {th:4.2f}: {reads/NT:6.1f} reads per token, energy {en/NT/NL:.3f} per cell", flush=True)
json.dump({str(k): v for k, v in res.items()}, open(OUT + "/softfloor.json", "w"))
