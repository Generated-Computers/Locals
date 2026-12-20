"""The floor with skipping (two-state path dual) for the 21 texts of plan_eval.py, memory empty at the start of each text
(an expert of one text is a different item from the same expert in another text; total room 1,040)."""
import numpy as np, json, time
OUT = "/Users/you/locals/results/ssd-research"
z = np.load(OUT + "/plan_uses.npz"); names = sorted({k.split("/")[0] for k in z.files})
NL, E, K, C = 40, 256, 8, 26 * 40
items, times, pen = [], [], []; t0 = 0
for ti, n in enumerate(names):
    top = z[n + "/top"].astype(np.int64); w = z[n + "/w"].astype(np.float64); T = top.shape[0]
    p = w * w / (w * w).sum(-1, keepdims=True)
    items.append((top + (np.arange(NL) * E)[None, :, None] + ti * NL * E).reshape(-1)); pen.append(p.reshape(-1)); times.append(np.repeat(np.arange(t0, t0 + T), NL * K)); t0 += T
items, times, pen = map(np.concatenate, (items, times, pen)); NT = t0
o = np.lexsort((times, items)); it, tm, pn = items[o], times[o], pen[o]
first = np.r_[True, it[1:] != it[:-1]]; gap = np.r_[0, np.diff(tm)].astype(np.float64); gap[first] = 0.0
NU = np.unique(np.concatenate([np.linspace(0, 0.08, 41), np.geomspace(0.08, 1.0, 12)]))
MUS = [0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 7, 8, 10, 12, 16, 20, 30, 40, 80, 1e9]
def dual(mu):
    tot = np.zeros(len(NU)); a = b = None; fl = first.tolist(); gl = gap.tolist(); pl = pn.tolist()
    for i in range(len(fl)):
        if fl[i]:
            if a is not None: tot += np.minimum(a, b)
            a = np.ones(len(NU)); b = np.full(len(NU), min(mu * pl[i], 1e18))
        else:
            an = np.minimum(a + np.minimum(NU * gl[i], 1.0), b + 1.0); b = np.minimum(a, b) + mu * pl[i]; a = an
    tot += np.minimum(a, b); return tot - NU * C * NT
L = {mu: dual(mu).max() for mu in MUS}
print("tokens", NT, "distinct items", int(first.sum()))
res = {}
for e in (0.0, 0.02, 0.051, 0.066, 0.098, 0.10, 0.112, 0.135, 0.152, 0.2):
    P = e * NT * NL
    best = max((L[mu] - (mu * P if mu < 1e8 else (0 if e == 0 else 1e30))) for mu in MUS); res[e] = max(best, 0) / NT
    print(f"   energy {e:5.3f} per cell: at least {res[e]:5.1f} reads per token")
print("   combined cost at mu = 3, 5, 8 (reads + mu * energy per token):", [round(L[m] / NT, 1) for m in (3, 5, 8)])
json.dump({str(k): v for k, v in res.items()}, open(OUT + "/floor_plan.json", "w"))
