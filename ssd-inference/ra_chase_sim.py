"""(ra_chase_sim.py) What a run-ahead under REAL TIMING could give at best: recorded exact routing (plan_uses.npz), the
rule of ra_policy.py, and a prediction that is PERFECT but only reaches as far as one run-ahead has got.

The run-ahead is restarted after token b0 and makes rho tokens while the real run makes one; at each token its guess
of that token is right with probability a (independent), otherwise it is restarted. Before real token t it has made
floor(rho * (t - b0 - 1)) tokens, so the prediction covers the next  min(b0 + floor(rho * (t - b0 - 1)), t + w) - t
tokens (none if that is not positive). Same lead process for all 40 layers of a text.
Output: combined cost (reads + mu * energy skipped per token) and the share of the gain of a perfect 8-token prediction.
"""
import sys, json, time
import numpy as np
from ra_policy import LayerMemory, INF

OUT = "/Users/you/locals/results/ssd-research"
W = 8


def leads(T, rho, a, rng):
    out = np.zeros(T, np.int64); b0 = -1
    for t in range(T):
        if t > 0 and (b0 < 0 or rng.random() > a): b0 = t - 1
        if b0 >= 0:
            F = t + W if rho == INF else min(b0 + int(rho * (t - b0 - 1) + 1e-9), t + W)
            out[t] = max(F - t, 0)
    return out


def simulate(args):
    mu, rho, a, seed = args
    z = np.load(OUT + "/plan_uses.npz"); names = sorted({k.split("/")[0] for k in z.files})
    rng = np.random.default_rng(seed); reads = 0; energy = 0.0; tot = 0; lead_sum = 0
    for n in names:
        top = z[n + "/top"].astype(np.int64); wt = z[n + "/w"].astype(np.float64); T, NL = top.shape[:2]
        p = wt * wt / (wt * wt).sum(-1, keepdims=True); tot += T
        L = leads(T, rho, a, rng) if rho > 0 else np.zeros(T, np.int64); lead_sum += L.sum()
        for i in range(NL):
            lm = LayerMemory(26, mu, 0.03); ti = top[:, i]; pi = p[:, i]
            for t in range(T):
                h = int(L[t])
                if h: lm.step(ti[t].tolist(), pi[t].tolist(), ti[t + 1: t + 1 + h], pi[t + 1: t + 1 + h])
                else: lm.step(ti[t].tolist(), pi[t].tolist())
            reads += lm.reads; energy += lm.energy
    return dict(mu=mu, rho=rho if rho != INF else "inf", a=a, reads=reads / tot, energy=energy / tot / 40, cost=reads / tot + mu * energy / tot, lead=lead_sum / tot)


if __name__ == "__main__":
    from multiprocessing import Pool
    MUS = [8.0, 12.0]; RHOS = [1.0, 1.25, 1.5, 2.0, 3.0, INF]; AS = [0.5, 0.7, 0.85, 0.95, 1.0]
    jobs = [(mu, 0.0, 1.0, 0) for mu in MUS] + [(mu, rho, a, 1) for mu in MUS for rho in RHOS for a in AS]
    t0 = time.time()
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as pool: res = pool.map(simulate, jobs, chunksize=1)
    json.dump(res, open(OUT + "/ra_chase_sim.json", "w"), indent=1)
    print(f"{len(jobs)} runs in {time.time()-t0:.0f}s")
    for mu in MUS:
        none = [r for r in res if r["mu"] == mu and r["rho"] == 0.0][0]; full = [r for r in res if r["mu"] == mu and r["rho"] == "inf" and r["a"] == 1.0][0]
        print(f"mu {mu:g}: no prediction cost {none['cost']:.1f} ({none['reads']:.1f} reads, energy {none['energy']:.3f}); perfect 8-token prediction {full['cost']:.1f} ({full['reads']:.1f} reads, energy {full['energy']:.3f})")
        print("   share of that gain (mean tokens of lookahead) by run-ahead speed rho (rows) and probability a that a guessed token is right (columns " + ", ".join(f"{a:g}" for a in AS) + ")")
        for rho in RHOS:
            cells = []
            for a in AS:
                r = [x for x in res if x["mu"] == mu and x["rho"] == (rho if rho != INF else "inf") and x["a"] == a][0]
                cells.append(f"{100*(none['cost']-r['cost'])/(none['cost']-full['cost']):4.0f}% ({r['lead']:.1f})")
            print(f"   rho {rho if rho != INF else 'inf':>5}: " + "  ".join(cells))
