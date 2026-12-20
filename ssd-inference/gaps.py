"""The price of foresight, from the gaps between successive uses of the same expert.
Relaxed problem: the cache holds C experts ON AVERAGE (not at every instant). Then
  - without foresight, a rule that looks only at an expert's age keeps it T tokens after each use (TTL; LRU is this
    with one T for all): occupancy = mean of min(gap, T), miss when gap > T;
  - with foresight, keep it iff its next gap is at most theta: occupancy = mean of gap over kept, miss when gap > theta;
  - with a feature known at the time of use, T may depend on the feature (thresholds chosen by a Lagrange multiplier).
All three are computed from the trace; the first and last are in-sample."""
import numpy as np, json
OUT = "/Users/you/locals/results/ssd-research"
z = np.load(OUT + "/trace.npz")
order = ["legal_license", "chat_explain", "python_stdlib", "chat_russian", "man_tar", "chat_code", "json_config", "markdown_readme", "chat_json", "c_code"]
NL, E, K = 40, 256, 8
items, ranks, times = [], [], []
t0 = 0
for n in order:
    lg = z[n + "/logits"].astype(np.float32); T = lg.shape[0]
    srt = np.argsort(-lg, axis=-1)[..., :K]                               # by score, best first
    items.append((srt + (np.arange(NL) * E)[None, :, None]).reshape(-1))
    ranks.append(np.tile(np.arange(K), T * NL)); times.append(np.repeat(np.arange(t0, t0 + T), NL * K)); t0 += T
items, ranks, times = map(np.concatenate, (items, ranks, times)); NT = t0; R = len(items)
o = np.lexsort((times, items)); it, tm, rk = items[o], times[o], ranks[o]
same = np.r_[it[1:] == it[:-1], False]
gap = np.where(same, np.r_[tm[1:], 0] - tm, 0).astype(np.float64); gap[~same] = np.inf
rest = NT - tm                                                             # tokens left in the trace
first = np.r_[True, it[1:] != it[:-1]]
# feature: uses of this expert in the previous 64 tokens (before this use)
cnt = np.zeros(R, np.int32)
start = np.flatnonzero(first); end = np.r_[start[1:], R]
for a, b in zip(start, end):
    t = tm[a:b]; cnt[a:b] = np.arange(b - a) - np.searchsorted(t, t - 64, side="left")
cold = first.sum() / NT                                                    # first uses: a miss for every rule
print(f"requests {R}, tokens {NT}; gaps (tokens) quantiles 25/50/75/90/99%: {np.percentile(gap[np.isfinite(gap)], [25, 50, 75, 90, 99]).tolist()}; never used again in the trace: {100*np.isinf(gap).mean():.1f}%")

def ttl(T, sel=slice(None)):
    g, r = gap[sel], rest[sel]
    hold = np.minimum(np.where(np.isinf(g), r, g), T); miss = np.isfinite(g) & (g > T)
    return hold.sum(), miss.sum()
def off(theta):
    keep = np.isfinite(gap) & (gap <= theta)
    return np.where(keep, gap, 1.0).sum(), (np.isfinite(gap) & ~keep).sum()
grid = np.unique(np.round(np.geomspace(1, 4000, 160))).astype(int)
A = np.array([ttl(T) for T in grid]); B = np.array([off(T) for T in grid])
def at(curve, C):
    occ, miss = curve[:, 0] / NT, curve[:, 1] / NT + cold
    return float(np.interp(C, occ, miss)) / (NL * K)
# feature-dependent TTL: classes, each with its own T, chosen for a common price nu per expert-token held
def classes(kind):
    if kind == "recent uses": c = np.digitize(cnt, [1, 2, 4, 8, 16, 32])
    elif kind == "router rank": c = rk
    else: c = np.digitize(cnt, [1, 2, 4, 8, 16, 32]) * K + rk
    return c
def feature_curve(kind):
    c = classes(kind); out = []
    per = {}
    for v in np.unique(c):
        sel = c == v; per[v] = np.array([ttl(T, sel) for T in grid])
    for nu in np.geomspace(1e-4, 2, 120):
        occ = miss = 0.0
        for v, tab in per.items():
            j = np.argmin(tab[:, 1] + nu * tab[:, 0]); occ += tab[j, 0]; miss += tab[j, 1]
        out.append((occ, miss))
    out = np.array(sorted(out)); return out
F = {k: feature_curve(k) for k in ("recent uses", "router rank", "recent uses x router rank")}
sim = {1024: (34.8, 18.1), 2048: (18.5, 8.6), 3072: (10.3, 4.5), 4096: (5.6, 2.6), 6144: (2.2, 1.1)}
print("\nmiss rate (share of a token's 320 requests) at average occupancy C:")
print("   C      one TTL for all | TTL by recent uses | by router rank | by both | foresight (keep iff next gap <= theta) || simulated with hard capacity: LRU, furthest next use")
res = {}
for C in (1024, 2048, 3072, 4096, 6144):
    row = [at(A, C)] + [at(F[k], C) for k in F] + [at(B, C)]
    res[C] = row
    print(f"   {C:5d}  {100*row[0]:5.1f}%          | {100*row[1]:5.1f}%             | {100*row[2]:5.1f}%         | {100*row[3]:5.1f}%  | {100*row[4]:5.1f}%                                 || {sim[C][0]}%, {sim[C][1]}%")
print("\nhow well is 'used again within 16 tokens' known at the time of use?")
y = np.isfinite(gap) & (gap <= 16)
print(f"   overall: {100*y.mean():.1f}%")
for lo, hi in ((0, 1), (1, 2), (2, 4), (4, 8), (8, 16), (16, 32), (32, 65)):
    s = (cnt >= lo) & (cnt < hi); print(f"   {lo:2d}-{hi-1:2d} uses in the previous 64 tokens ({100*s.mean():4.1f}% of requests): {100*y[s].mean():5.1f}%")
for r in range(K):
    s = rk == r; print(f"   router rank {r+1}: {100*y[s].mean():5.1f}%")
json.dump({str(k): v for k, v in res.items()}, open(OUT + "/gaps.json", "w"))
