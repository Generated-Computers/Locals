"""One layer's memory of experts for one stream, with reads decided from a PREDICTION of the next few tokens' requests.

A cell (token, layer) asks for 8 experts with energy shares p (p = w^2 / sum w^2 of the router's normalised weights).
An expert in memory is applied. An absent one is either read (cost 1) or skipped (cost mu * p). With a prediction of the
requests of the next h tokens the choice is the first move of the two-state shortest path of plan_eval.py run on the
predicted uses of that expert (holding it over a gap of g tokens is priced at min(nu * g, 1)); with no prediction it
is the threshold rule: read iff mu * p > 1. Memory holds at most `cap` experts; the one evicted is the one whose
predicted next use is furthest, least recently used first among those with no predicted use.

Run as a script: the rule on the recorded exact routing (plan_uses.npz) with a perfect prediction of the next w tokens.
"""
import sys, json, time
from collections import OrderedDict
import numpy as np

K, E = 8, 256
INF = float("inf")


def first_move(p0, leads, ps, mu, nu):
    """True: read now. leads: tokens ahead (increasing) of the predicted uses, ps: their energy shares."""
    ra, rb = 1.0, INF
    sa, sb = INF, mu * p0
    prev = 0
    for d, q in zip(leads, ps):
        hold = min(nu * (d - prev), 1.0); prev = d; c = mu * q
        ra, rb = min(ra + hold, rb + 1.0), min(ra, rb) + c
        sa, sb = min(sa + hold, sb + 1.0), min(sa, sb) + c
    return min(ra, rb) < min(sa, sb)


class LayerMemory:
    __slots__ = ("cap", "mu", "nu", "trust", "wthr", "mem", "free", "reads", "energy", "forced", "cells", "hits")

    def __init__(self, cap, mu, nu=0.03, trust=1.0, wthr=None):
        self.cap, self.mu, self.nu, self.trust, self.wthr = cap, mu, nu, trust, wthr   # wthr: plan_eval.py's "drop" rule (read iff weight >= wthr)
        self.mem = OrderedDict()                 # expert -> slot, least recently applied first
        self.free = list(range(cap - 1, -1, -1))
        self.reads = 0; self.energy = 0.0; self.forced = 0; self.cells = 0; self.hits = 0

    def step(self, tr, p, ptop=None, pp=None, wn=None):
        """tr: the 8 experts asked for (ints), p: their energy shares. ptop, pp (h, 8): predicted requests of the next
        h tokens (row 0 = the next token) and their energy shares, or None.
        Returns (keep: list of 8 bools, slots: list of 8 slot numbers (-1 if skipped), fetched: list of (expert, slot))."""
        mem = self.mem; mu = self.mu
        keep = [e in mem for e in tr]
        fetch = []
        have = ptop is not None and len(ptop) > 0
        if mu == INF:                                              # exact: everything is read
            for j in range(K):
                if not keep[j]: keep[j] = True; fetch.append(tr[j])
        elif self.wthr is not None:
            for j in range(K):
                if not keep[j] and wn[j] >= self.wthr: keep[j] = True; fetch.append(tr[j])
            if not any(keep): keep[0] = True; fetch.append(tr[0]); self.forced += 1
        else:
            for j in range(K):
                if keep[j]: continue
                e = tr[j]
                if have:
                    d, c = np.nonzero(ptop == e)
                    if len(d):
                        rd = first_move(p[j], (d + 1).tolist(), (pp[d, c] * self.trust).tolist(), mu, self.nu)
                    else:
                        rd = mu * p[j] > 1.0
                else:
                    rd = mu * p[j] > 1.0
                if rd: keep[j] = True; fetch.append(e)
            if not any(keep):
                j = int(np.argmax(p)); keep[j] = True; fetch.append(tr[j]); self.forced += 1
        for j in range(K):
            if keep[j]:
                if tr[j] in mem: mem.move_to_end(tr[j]); self.hits += 1
            else:
                self.energy += p[j]
        need = len(mem) + len(fetch) - self.cap
        if need > 0:
            cur = set(tr)
            cands = [e for e in mem if e not in cur]              # least recently used first
            if have:
                ca = np.array(cands)
                hit = (ptop[:, :, None] == ca[None, None, :]).any(axis=1)      # (h, n)
                nxt = np.where(hit.any(axis=0), hit.argmax(axis=0), len(ptop) + 1)
                order = np.lexsort((np.arange(len(cands)), -nxt))                 # furthest predicted use first, then LRU
                victims = [cands[i] for i in order[:need]]
            else:
                victims = cands[:need]
            for e in victims: self.free.append(mem.pop(e))
        fetched = []
        for e in fetch:
            s = self.free.pop(); mem[e] = s; fetched.append((e, s)); self.reads += 1
        self.cells += 1
        return keep, [mem[tr[j]] if keep[j] else -1 for j in range(K)], fetched


def simulate(args):
    """The rule on recorded routing. pred: 'oracle' (the true next w tokens), 'mirror' (the last w tokens, newest first,
    offered as if they were the next ones), 'none'."""
    mu, nu, w, pred, cap, path = args
    z = np.load(path); names = sorted({k.split("/")[0] for k in z.files})
    reads = 0; energy = 0.0; forced = 0; tot = 0
    for n in names:
        top = z[n + "/top"].astype(np.int64); wt = z[n + "/w"].astype(np.float64); T, NL = top.shape[:2]
        p = wt * wt / (wt * wt).sum(-1, keepdims=True); tot += T
        for i in range(NL):
            lm = LayerMemory(cap, mu, nu); ti = top[:, i]; pi = p[:, i]
            for t in range(T):
                if pred == "oracle" and w: a, b = ti[t + 1: t + 1 + w], pi[t + 1: t + 1 + w]
                elif pred == "mirror" and w: a, b = ti[max(t - w, 0): t][::-1], pi[max(t - w, 0): t][::-1]
                else: a = b = None
                lm.step(ti[t].tolist(), pi[t].tolist(), a, b)
            reads += lm.reads; energy += lm.energy; forced += lm.forced
    return dict(mu=mu, nu=nu, w=w, pred=pred, reads=reads / tot, energy=energy / tot / 40, forced=forced / tot)


if __name__ == "__main__":
    from multiprocessing import Pool
    OUT = "/Users/you/locals/results/ssd-research"
    path = OUT + "/plan_uses.npz"; cap = 26
    MUS = [float(x) for x in (sys.argv[1].split(",") if len(sys.argv) > 1 else ["3", "5", "8", "12"])]
    WS = [int(x) for x in (sys.argv[2].split(",") if len(sys.argv) > 2 else ["1", "2", "4", "8", "16", "32", "128"])]
    NUS = [float(x) for x in (sys.argv[3].split(",") if len(sys.argv) > 3 else ["0.01", "0.03", "0.07"])]
    jobs = [(INF, 0.0, 0, "none", cap, path)] + [(mu, 0.0, 0, "none", cap, path) for mu in MUS]
    jobs += [(mu, nu, w, "oracle", cap, path) for mu in MUS for w in WS for nu in NUS]
    jobs += [(mu, nu, w, "mirror", cap, path) for mu in MUS for w in (8, 32) for nu in NUS]
    t0 = time.time()
    with Pool(8) as pool: res = pool.map(simulate, jobs, chunksize=1)
    json.dump(res, open(OUT + "/ra_trace_sim.json", "w"), indent=1)
    print(f"{len(jobs)} runs in {time.time()-t0:.0f}s")
    print("exact (LRU, everything read):", [round(r["reads"], 1) for r in res if r["mu"] == INF])
    for mu in MUS:
        base = [r for r in res if r["mu"] == mu and r["pred"] == "none"][0]
        print(f"mu {mu:g}: no prediction: {base['reads']:.1f} reads, energy {base['energy']:.3f}, cost {base['reads'] + mu * base['energy'] * 40:.1f}")
        for pred in ("oracle", "mirror"):
            for w in sorted({r["w"] for r in res if r["pred"] == pred}):
                rs = [r for r in res if r["mu"] == mu and r["pred"] == pred and r["w"] == w]
                if not rs: continue
                b = min(rs, key=lambda r: r["reads"] + mu * r["energy"] * 40)
                print(f"   {pred} window {w:3d}: {b['reads']:5.1f} reads, energy {b['energy']:.3f}, cost {b['reads'] + mu * b['energy'] * 40:5.1f} (nu {b['nu']})   "
                      + " | ".join(f"nu {r['nu']}: {r['reads']:.1f}/{r['energy']:.3f}" for r in rs))
