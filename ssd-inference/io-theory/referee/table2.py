"""Referee: Table 2 (generation order) and the survival table, recomputed.
usage: table2.py [tie] [order]   order in {asc, desc, logit}: order of a cell's 8 items in the request sequence."""
import sys, heapq, numpy as np
from collections import OrderedDict
from common import *

tie = sys.argv[1] if len(sys.argv) > 1 else 'low'
order = sys.argv[2] if len(sys.argv) > 2 else 'asc'
it = items_concat(GEN_ORDER, tie)            # (T, 40, 8), ascending expert index inside a cell
T = it.shape[0]
N = T * L
if order == 'desc':
    it = it[..., ::-1]
elif order == 'logit':                        # descending logit (router's rank)
    lg = np.concatenate([logits(n) for n in GEN_ORDER]).astype(np.float32)
    v = np.take_along_axis(lg, it - (np.arange(L) * E)[None, :, None], axis=-1)
    o = np.argsort(-v, axis=-1, kind='stable')
    it = np.take_along_axis(it, o, axis=-1)
seq = it.reshape(-1)
cell = np.repeat(np.arange(N), K)             # cell index of each request
print(f'tie={tie} order={order} tokens T={T} cells N={N} uses={len(seq)}')

# ---- gaps
o = np.argsort(seq, kind='stable')
s_sorted = seq[o]; c_sorted = cell[o]
same = s_sorted[1:] == s_sorted[:-1]
gaps_cells = (c_sorted[1:] - c_sorted[:-1])[same]
F = len(np.unique(seq)); G = len(gaps_cells)
assert (gaps_cells % L == 0).all() and (gaps_cells > 0).all()
gam = gaps_cells // L                         # gaps in tokens
print(f'F={F} G={G}  (note: F=10,104 G=2,569,416)  F+G={F+G} uses={len(seq)}')

# next use index for each request (for Belady), inf if none
nxt = np.full(len(seq), np.iinfo(np.int64).max, dtype=np.int64)
nxt[o[:-1][same]] = o[1:][same]

# ---- floor
gs = np.sort(gaps_cells); cs = np.cumsum(gs)
Cs = (512, 1024, 2048, 3072, 4096)
floor = {}
for C in Cs:
    Kc = int(np.searchsorted(cs, C * N, side='right'))
    Kc1 = int(np.searchsorted(cs, C * (N - 1), side='right'))
    floor[C] = (F + G - Kc) / T
    print(f'floor C={C}: K(CN)={Kc} floor/token={(F+G-Kc)/T:.2f}   with C(N-1): {(F+G-Kc1)/T:.2f}')


# ---- simulations
def lru(seq, C):
    od = OrderedDict(); miss = 0
    for x in seq:
        if x in od:
            od.move_to_end(x)
        else:
            miss += 1
            if len(od) >= C:
                od.popitem(last=False)
            od[x] = 1
    return miss


def lru_hits_first(it3, C):
    """LRU that first touches the cell's items that are present, then fetches the rest."""
    od = OrderedDict(); miss = 0
    for row in it3:
        present = [x for x in row if x in od]
        absent = [x for x in row if x not in od]
        for x in present:
            od.move_to_end(x)
        for x in absent:
            miss += 1
            if len(od) >= C:
                od.popitem(last=False)
            od[x] = 1
    return miss


def lru_selfevict(it3, C):
    """count the fetches of fixed-order LRU that follow an eviction of a not-yet-applied item of the same cell."""
    od = OrderedDict(); bad = 0
    for row in it3:
        pending = set(row)
        for x in row:
            pending.discard(x)
            if x in od:
                od.move_to_end(x)
            else:
                if len(od) >= C:
                    y, _ = od.popitem(last=False)
                    if y in pending:
                        bad += 1
                od[x] = 1
    return bad


def belady(seq, nxt, C):
    INF = np.iinfo(np.int64).max
    cache = {}                # item -> its next use
    heap = []
    miss = 0
    for i in range(len(seq)):
        x = seq[i]; nx = nxt[i]
        if x in cache:
            cache[x] = nx
            heapq.heappush(heap, (-nx, x))
        else:
            miss += 1
            if len(cache) >= C:
                while True:
                    negn, y = heapq.heappop(heap)
                    if y in cache and cache[y] == -negn:
                        del cache[y]
                        break
            cache[x] = nx
            heapq.heappush(heap, (-nx, x))
    return miss


seql = seq.tolist(); nxtl = nxt.tolist()
it3 = it.reshape(N, K).tolist()
res = {}
for C in Cs:
    b = belady(seql, nxtl, C)
    l = lru(seql, C)
    lh = lru_hits_first(it3, C)
    se = lru_selfevict(it3, C)
    res[C] = (b / T, l / T, lh / T)
    print(f'C={C}: belady {b/T:.2f}  LRU fixed order {l/T:.2f}  LRU hits-first {lh/T:.2f}  self-evictions {se}'
          f'  floor/belady {floor[C]/(b/T):.3f}')

# ---- blind rule hull (averaged model)
hmax = int(gam.max())
cnt = np.bincount(gam, minlength=hmax + 2)                     # cnt[g] gaps of length g tokens
surv = G - np.cumsum(cnt)                                      # surv[h] = #gaps > h
hs = np.arange(0, hmax + 1)
sum_min = np.concatenate([[0], np.cumsum(surv[:-1])])[:hmax + 1]   # sum over gaps of min(gap, h) = sum_{x<h} surv[x]


def hull_eval(occ, mis, c):
    """lower convex hull of points, value at abscissa c (points sorted by occ increasing, mis decreasing)."""
    pts = sorted(zip(occ, mis))
    hull = []
    for p in pts:
        while len(hull) >= 2:
            (x1, y1), (x2, y2) = hull[-2], hull[-1]
            if (x2 - x1) * (p[1] - y1) - (y2 - y1) * (p[0] - x1) <= 0:
                hull.pop()
            else:
                break
        hull.append(p)
    xs = np.array([p[0] for p in hull]); ys = np.array([p[1] for p in hull])
    if c >= xs[-1]:
        return ys[-1], None
    return float(np.interp(c, xs, ys)), None


def single_eval(occ, mis, c):
    """best single integer holding time with occupancy <= c, and linear interpolation along the curve."""
    k = int(np.searchsorted(occ, c, side='right')) - 1
    interp = float(np.interp(c, occ, mis))
    return mis[k], interp, k


variants = {
    'A: gaps only; last uses hold nothing': (sum_min / T, surv[:hmax + 1] / T + F / T),
    'B: last uses held h': ((sum_min + F * hs) / T, surv[:hmax + 1] / T + F / T),
}
# C: last uses held min(h, tokens to end of trace)
last_tok = np.zeros(F, dtype=np.int64)
lastmask = np.ones(len(seq), bool); lastmask[o[:-1][same]] = False
rem = T - (cell[lastmask] // L)               # tokens until the end, counting its own
remcnt = np.bincount(rem, minlength=hmax + 2)
remsurv = F - np.cumsum(remcnt)
rem_min = np.concatenate([[0], np.cumsum(remsurv[:-1])])[:hmax + 1]
variants['C: last uses held min(h, to end)'] = ((sum_min + rem_min) / T, surv[:hmax + 1] / T + F / T)
for name, (occ, mis) in variants.items():
    print('blind', name)
    for C in Cs:
        hv, _ = hull_eval(occ, mis, C)
        sv, si, k = single_eval(occ, mis, C)
        print(f'   C={C}: hull {hv:.2f}  single integer h={k}: {sv:.2f}  interpolated curve {si:.2f}'
              f'  ratio hull/floor {hv/floor[C]:.3f}  LRU/hull {res[C][1]/hv:.3f}')

# ---- survival table
print('survival P(gap > x), x in tokens; exponent log2(S(x)/S(2x))')
xs = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
S = [surv[x] / G if x <= hmax else 0.0 for x in xs]
for i, x in enumerate(xs[:-1]):
    print(f'   x={x:5d} S={S[i]:.4f} exponent={np.log2(S[i]/S[i+1]):.3f}')
print(f'   x=1024 S={S[-1]:.4f}')
# hazard rate (discrete) monotonicity
atrisk = G - np.cumsum(cnt)[:hmax]
haz = cnt[1:hmax + 1] / np.maximum(atrisk, 1)
print('discrete hazard P(gap=x | gap>=x), x=1..12:', np.round(haz[:12], 4))
inc = [(x + 1, round(float(haz[x - 1]), 5), round(float(haz[x]), 5), round(float((haz[x] - haz[x - 1]) / np.sqrt(haz[x] / atrisk[x] + haz[x - 1] / atrisk[x - 1])), 1)) for x in range(1, 200) if haz[x] > haz[x - 1]]
print('increases of the hazard for x<200 (x, r(x-1), r(x), z if gaps were independent):', len(inc), [i for i in inc if i[3] > 3][:12])
# binned hazard over dyadic bins: -ln(S(2x)/S(x))/x
print('dyadic mean hazard:', [round(float(-np.log(S[i + 1] / S[i]) / xs[i]), 5) for i in range(len(xs) - 1)])
