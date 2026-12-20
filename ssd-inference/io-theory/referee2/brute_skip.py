"""Brute force for Theorem softfloor: exact minimum of Q + mu*P over ALL skip schedules (arbitrary fetches/evictions at
any time, applications one at a time, any subset skipped), by Dijkstra over (cell, memory set, decided uses of the cell).
Compared with max over nu of sum_x V_x(nu, mu) - nu*C*(N-1) (gaps in cells)."""
import heapq, itertools, random, sys
import numpy as np

def opt(cells, pen, nitems, C, mu):
    N = len(cells)
    start = (0, frozenset(), frozenset())
    dist = {start: 0.0}; pq = [(0.0, 0, start)]; cnt = 1
    while pq:
        d, _, s = heapq.heappop(pq)
        if d > dist.get(s, 1e18) + 1e-12: continue
        n, M, dec = s
        if n == N: return d
        B = cells[n]
        nxt = []
        if len(dec) == len(B):
            nxt.append((0.0, (n + 1, M, frozenset())))
        else:
            for j, e in enumerate(B):
                if j in dec: continue
                nxt.append((mu * pen[n][j], (n, M, dec | {j})))           # skip
                if e in M: nxt.append((0.0, (n, M, dec | {j})))           # apply
        for x in range(nitems):                                           # fetch anything, any time
            if x not in M and len(M) < C: nxt.append((1.0, (n, M | {x}, dec)))
        for x in M: nxt.append((0.0, (n, M - {x}, dec)))                  # evict
        for c, t in nxt:
            nd = d + c
            if nd < dist.get(t, 1e18) - 1e-12:
                dist[t] = nd; heapq.heappush(pq, (nd, cnt, t)); cnt += 1
    raise RuntimeError

def bound(cells, pen, C, mu, nus):
    N = len(cells); uses = {}
    for n, B in enumerate(cells):
        for j, e in enumerate(B): uses.setdefault(e, []).append((n, pen[n][j]))
    tot = np.zeros(len(nus))
    for e, u in uses.items():
        a = np.ones(len(nus)); b = np.full(len(nus), mu * u[0][1])
        for i in range(1, len(u)):
            g = u[i][0] - u[i - 1][0]
            an = np.minimum(a + np.minimum(nus * g, 1.0), b + 1.0)
            b = np.minimum(a, b) + mu * u[i][1]; a = an
        tot += np.minimum(a, b)
    return tot - nus * C * (N - 1)

def area_floor(cells, C):
    N = len(cells); last = {}; gaps = []; F = 0
    for n, B in enumerate(cells):
        for e in B:
            if e in last: gaps.append(n - last[e])
            else: F += 1
            last[e] = n
    gaps.sort(); S = C * N; K = 0
    for g in gaps:
        if S >= g: S -= g; K += 1
        else: break
    return F + len(gaps) - K

rng = random.Random(int(sys.argv[1]) if len(sys.argv) > 1 else 1)
nus = np.unique(np.concatenate([np.linspace(0, 1.5, 1501), 1.0 / np.arange(1, 40)]))
worst = -1e9; ntests = 0; tight = 0; viol = []
import time; t0 = time.time()
while time.time() - t0 < float(sys.argv[2]) if len(sys.argv) > 2 else 60:
    layered = rng.random() < 0.6
    k = rng.choice([1, 2, 2, 3]); C = rng.choice([1, 2, 2, 3])
    if layered:
        L = rng.choice([1, 2, 3]); E = rng.choice([k, k + 1, k + 2]); T = rng.choice([2, 3, 4, 5]); N = T * L
        if L * E > 7 or N > 10: continue
        cells = [tuple(l * E + e for e in rng.sample(range(E), k)) for t in range(T) for l in range(L)]
        nitems = L * E
    else:
        nitems = rng.choice([k, k + 1, k + 2, k + 3]); N = rng.choice([3, 4, 5, 6, 7, 8])
        if nitems > 7: continue
        cells = [tuple(rng.sample(range(nitems), k)) for _ in range(N)]
    mode = rng.choice(["energy", "rand", "zeroes"])
    pen = []
    for B in cells:
        if mode == "energy":
            w = np.array([rng.random() + 0.05 for _ in B]); w /= w.sum(); p = w * w / (w * w).sum()
        elif mode == "rand": p = np.array([rng.random() * 2 for _ in B])
        else: p = np.array([rng.choice([0.0, 0.0, 0.3, 1.0]) for _ in B])
        pen.append(p.tolist())
    for mu in [rng.choice([0.0, 0.3, 0.7, 1.0, 1.5, 2.5, 5.0, 12.0]), 1e6]:
        o = opt(cells, pen, nitems, C, mu)
        bd = bound(cells, pen, C, mu, nus); b = bd.max()
        ntests += 1
        if b > o + 1e-9: viol.append((cells, pen, C, mu, o, b, float(nus[bd.argmax()])))
        if abs(b - o) < 1e-9: tight += 1
        worst = max(worst, b - o)
        if mu == 1e6 and mode != "zeroes":
            af = area_floor(cells, C)
            if af > o + 1e-9: viol.append(("AREA", cells, C, o, af))
print(f"tests {ntests}  violations {len(viol)}  max(bound - optimum) {worst:.6f}  bound equals optimum in {tight} ({100*tight/ntests:.1f}%)")
for v in viol[:5]: print(v)
