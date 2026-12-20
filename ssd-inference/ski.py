"""Open loop on the exact routing: online rules for 'skip or read' a missing expert, in the plane (reads, energy).
theta  : read iff the expert's weight in the cell is at least theta
ski    : ski rental. Each missing expert accumulates the energy of its skipped uses; it is read when the sum reaches kappa
         (the sum is cleared when it is read, and forgotten after W tokens without a request)
Eviction: LRU, 26 experts a layer."""
import numpy as np, json
from collections import OrderedDict
OUT = "/Users/you/locals/results/ssd-research"
z = np.load(OUT + "/trace.npz")
order = ["legal_license","chat_explain","python_stdlib","chat_russian","man_tar","chat_code","json_config","markdown_readme","chat_json","c_code"]
NL, E, K, CAP = 40, 256, 8, 26
cells = []; NT = 0
for n in order:
    lg = z[n + "/logits"].astype(np.float64); T = lg.shape[0]
    top = np.argsort(-lg, axis=-1)[..., :K]
    g = np.take_along_axis(lg, top, -1); g = np.exp(g - g.max(-1, keepdims=True)); w = g / g.sum(-1, keepdims=True)
    cells.append((top, w, w * w / (w * w).sum(-1, keepdims=True))); NT += T
floor = json.load(open(OUT + "/softfloor.json"))
fe = sorted((float(k), v) for k, v in floor.items() if not k.startswith("rule")); fx = [a for a, _ in fe]; fy = [b for _, b in fe]

def run(rule, par, W=1e9):
    reads = 0; en = 0.0
    for (top, w, p) in cells:
        T = top.shape[0]
        for l in range(NL):
            lru = OrderedDict(); acc = {}; last = {}
            tl = top[:, l].tolist(); wl = w[:, l].tolist(); pl = p[:, l].tolist()
            for t in range(T):
                fetch = []
                for j in range(K):
                    e = tl[t][j]
                    if e in lru: lru.move_to_end(e); continue
                    if rule == "theta": take = wl[t][j] >= par
                    else:
                        a = acc.get(e, 0.0) if t - last.get(e, -10**9) <= W else 0.0
                        a += pl[t][j]; last[e] = t
                        take = a >= par
                        acc[e] = 0.0 if take else a
                    if take: fetch.append(e)
                    else: en += pl[t][j]
                for e in fetch: lru[e] = 1; reads += 1
                while len(lru) > CAP: lru.popitem(last=False)
    return reads / NT, en / NT / NL

print("rule | reads per token | energy per cell | floor at that energy | ratio")
res = {}
for rule, par, W in [("theta", 0.10, 0), ("theta", 0.11, 0), ("theta", 0.12, 0), ("theta", 0.14, 0)] + [("ski", k, W) for W in (1e9, 16, 4) for k in (0.1, 0.15, 0.2, 0.3, 0.45, 0.7)]:
    r, e = run(rule, par, W); f = float(np.interp(e, fx, fy))
    res[f"{rule}_{par}_{W:g}"] = (r, e, f)
    print(f"   {rule:5s} {par:4.2f} W={W:<6g} | {r:6.1f} | {e:.3f} | {f:5.1f} | {r/max(f,0.1):.1f}", flush=True)
json.dump(res, open(OUT + "/ski.json", "w"))
