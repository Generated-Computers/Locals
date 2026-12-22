"""Own simulation of the online skip rules on the trace (open loop): LRU 26 a layer, memory emptied at each text (as the author) or carried."""
import numpy as np, sys, json, time
from collections import OrderedDict
u = np.load("uses_default.npz"); top = u["top"]; w = u["w"]; lens = u["lens"]
NT, NL, K = top.shape; CAP = 26
p = w * w / (w * w).sum(-1, keepdims=True)
bounds = np.r_[0, np.cumsum(lens)]

def run(rule, par, W=1e9, top_always=False, reset=True):
    reads = 0; en = 0.0
    for l in range(NL):
        tl = top[:, l].tolist(); wl = w[:, l].tolist(); pl = p[:, l].tolist()
        lru = OrderedDict(); acc = {}; last = {}
        nb = 1
        for t in range(NT):
            if reset and t == bounds[nb]:
                lru = OrderedDict(); acc = {}; last = {}; nb += 1
            fetch = []
            for j in range(K):
                e = tl[t][j]
                if e in lru: lru.move_to_end(e); continue
                if rule == "theta": take = wl[t][j] >= par or (top_always and j == 0)
                else:
                    a = acc.get(e, 0.0) if t - last.get(e, -10**9) <= W else 0.0
                    a += pl[t][j]; last[e] = t; take = a >= par; acc[e] = 0.0 if take else a
                if take: fetch.append(e)
                else: en += pl[t][j]
            for e in fetch: lru[e] = 1; reads += 1
            while len(lru) > CAP: lru.popitem(last=False)
    return reads / NT, en / NT / NL

which = sys.argv[1]
res = {}
t0 = time.time()
if which == "theta":
    for ta in (True, False):
        for th in (0.0, 0.09, 0.10, 0.11, 0.12, 0.14, 0.17, 0.25):
            r, e = run("theta", th, top_always=ta); res[f"theta_{th}_{'top' if ta else 'notop'}"] = (r, e)
            print(f"theta {th:4.2f} top always read {ta}: reads {r:6.2f} energy/cell {e:.4f}   [{time.time()-t0:.0f}s]", flush=True)
    r, e = run("theta", 0.0, reset=False); print(f"LRU, memory carried across texts: reads {r:.2f}")
elif which == "ski":
    for W in (1e9, 16, 4):
        for k in (0.1, 0.15, 0.2, 0.3, 0.45, 0.7):
            r, e = run("ski", k, W=W); res[f"ski_{k}_{W:g}"] = (r, e)
            print(f"ski kappa {k:4.2f} W {W:g}: reads {r:6.2f} energy/cell {e:.4f}   [{time.time()-t0:.0f}s]", flush=True)
json.dump(res, open(f"rules2_{which}.json", "w"))
