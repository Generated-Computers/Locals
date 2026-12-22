"""Analyse trace.npz: locality of expert choices, cache policies, lookahead predictors, and tokens/s under the
measured cost model. Items are (layer, expert) pairs: 40 x 256 = 10,240; a token requests 40 sets of 8."""
import heapq, json, sys, time, functools
print = functools.partial(print, flush=True)
from collections import OrderedDict, Counter, defaultdict
import numpy as np

OUT = "/Users/you/locals/results/ssd-research"
z = np.load(OUT + "/trace.npz")
names = sorted({k.split("/")[0] for k in z.files})
order = ["legal_license", "chat_explain", "python_stdlib", "chat_russian", "man_tar", "chat_code", "json_config",
         "markdown_readme", "chat_json", "c_code"]
assert sorted(order) == names
NL, E, K = 40, 256, 8
top, wts, preds, ids = {}, {}, {}, {}
for n in names:
    lg = z[n + "/logits"].astype(np.float32)                      # (T, NL, E)
    idx = np.argpartition(-lg, K - 1, axis=-1)[..., :K]
    top[n] = np.sort(idx, axis=-1).astype(np.int32)              # (T, NL, K)
    p = np.exp(lg - lg.max(-1, keepdims=True)); p /= p.sum(-1, keepdims=True)
    w = np.take_along_axis(p, idx, -1); w /= w.sum(-1, keepdims=True)
    wts[n] = -np.sort(-w, axis=-1)
    preds[n] = z[n + "/pred"]
    ids[n] = z[n + "/ids"]
T = {n: top[n].shape[0] for n in names}
total = sum(T.values())
print(f"tokens {total}; texts: " + ", ".join(f"{n} {T[n]}" for n in order))
R = {}

# --- A. skew ---------------------------------------------------------------------------------------------------
cnt = np.zeros((NL, E), np.int64)
for n in names:
    for l in range(NL):
        cnt[l] += np.bincount(top[n][:, l].ravel(), minlength=E)
share = np.sort(cnt, axis=1)[:, ::-1] / cnt.sum(1, keepdims=True)
cum = share.cumsum(1)
ent = -(np.where(share > 0, share * np.log2(np.maximum(share, 1e-30)), 0)).sum(1)
print("\nA. skew of use per layer (all texts together)")
print(f"   entropy of the use distribution: mean {ent.mean():.2f} bits of 8.00 (min {ent.min():.2f}, max {ent.max():.2f})")
for m in (8, 16, 32, 64, 128):
    print(f"   the {m:3d} most used experts of a layer take {100*cum[:, m-1].mean():5.1f}% of its activations (min layer {100*cum[:, m-1].min():.1f}%, max {100*cum[:, m-1].max():.1f}%)")
print(f"   experts never used in {total} tokens: {int((cnt == 0).sum())} of {NL*E}")
R["skew"] = {str(m): float(cum[:, m - 1].mean()) for m in (8, 16, 32, 64, 128)}
print("   mean router weight of the chosen experts, sorted (1st..8th): " + " ".join(f"{x:.3f}" for x in np.concatenate([wts[n] for n in names]).mean((0, 1))))

# --- B. temporal locality and working sets ---------------------------------------------------------------------
print("\nB. locality in time (same layer)")
for d in (1, 2, 4, 8, 16, 64):
    num = den = 0
    for n in names:
        a = top[n]
        if T[n] <= d: continue
        cur, prev = a[d:], a[:-d]
        hit = (cur[..., :, None] == prev[..., None, :]).any(-1).sum()
        num += hit; den += cur.size
    print(f"   an expert of token t was also used at token t-{d}: {100*num/den:.1f}%")
for w in (1, 2, 4, 8, 16, 32, 64, 256):
    num = den = 0
    for n in names:
        a = top[n]
        for l in range(0, NL, 3):
            for t in range(w, T[n], max(1, T[n] // 60)):
                recent = set(a[t - w:t, l].ravel().tolist())
                num += sum(1 for e in a[t, l] if e in recent); den += K
    print(f"   ... used in the previous {w:3d} tokens (any of them): {100*num/den:.1f}%   (chance for one token back: {100*K/E:.1f}%)")
print("   distinct (layer, expert) pairs touched by the first n tokens of a text (of 10,240; a token touches 320):")
for nn in (1, 4, 16, 64, 256, 1024):
    vals = []
    for n in names:
        if T[n] >= nn:
            a = top[n][:nn] + (np.arange(NL) * E)[None, :, None]
            vals.append(len(np.unique(a)))
    print(f"      n={nn:5d}: mean {np.mean(vals):7.0f}  ({100*np.mean(vals)/(NL*E):.1f}%)  over {len(vals)} texts")
print("   union of experts over a window of w consecutive tokens (one pass of w rows), per layer, as a share of 8w:")
for w in (2, 3, 4, 8, 16):
    vals = []
    for n in names:
        a = top[n]
        for t in range(0, T[n] - w, 7):
            for l in range(0, NL, 4):
                vals.append(len(np.unique(a[t:t + w, l])) / (K * w))
    print(f"      w={w:2d}: {100*np.mean(vals):.1f}%")

# --- C. caches --------------------------------------------------------------------------------------------------
def sequence(order):
    seq = []
    for n in order:
        a = top[n] + (np.arange(NL) * E)[None, :, None]
        seq.append(a.reshape(-1, K))          # rows = (token, layer) sets, in the order the model needs them
    return np.concatenate(seq)

def lru(sets, C):
    c = OrderedDict(); miss = np.zeros(len(sets), np.int8)
    for i, s in enumerate(sets):
        m = 0
        for x in s.tolist():
            if x in c: c.move_to_end(x)
            else:
                m += 1; c[x] = 1
                if len(c) > C: c.popitem(last=False)
        miss[i] = m
    return miss

def lfu(sets, C):
    """evict the item used least often so far (counts over the whole past), ties to the one used longest ago;
    the current set is never evicted"""
    freq = Counter(); c = {}; miss = np.zeros(len(sets), np.int8); heap = []; clock = 0
    for i, s in enumerate(sets):
        m = 0; sl = s.tolist(); pinned = set(sl); back = []
        for x in sl:
            freq[x] += 1; clock += 1
            if x not in c: m += 1
            c[x] = (freq[x], clock); heapq.heappush(heap, (freq[x], clock, x))
        while len(c) > C:
            f, k, x = heapq.heappop(heap)
            if c.get(x) != (f, k): continue          # stale entry
            if x in pinned: back.append((f, k, x)); continue
            del c[x]
        for e in back: heapq.heappush(heap, e)
        miss[i] = m
    return miss

def belady(sets, C):
    """furthest next use, on the item sequence (a lower bound on misses for the set problem)"""
    flat = sets.reshape(-1); n = len(flat)
    nxt = np.full(n, n + 1, np.int64); last = {}
    for i in range(n - 1, -1, -1):
        x = int(flat[i]); nxt[i] = last.get(x, n + 1 + i); last[x] = i
    c = {}; heap = []; miss = np.zeros(len(sets), np.int8)
    fl = flat.tolist(); nx = nxt.tolist()
    for i in range(n):
        x = fl[i]
        if x not in c:
            miss[i // K] += 1
            if len(c) >= C:
                while True:
                    u, y = heapq.heappop(heap)
                    if y in c and c[y] == -u:
                        del c[y]; break
        c[x] = nx[i]; heapq.heappush(heap, (-nx[i], x))
    return miss

def static_top(sets_train, sets_test, C):
    f = Counter(sets_train.reshape(-1).tolist()); keep = {x for x, _ in f.most_common(C)}
    return np.array([sum(1 for x in s if x not in keep) for s in sets_test.tolist()], np.int8)

seq = sequence(order)
half_a = sequence(order[0::2]); half_b = sequence(order[1::2])
caps = [512, 1024, 2048, 3072, 4096, 5120, 6144, 7168, 8192, 9216]
print("\nC. caches of C (layer, expert) pairs, texts one after another; miss = share of the 320 requests of a token")
print("   C     C/10240   LRU     LFU     furthest-next-use(lower bound)   static top-C (other half)   layers/token with a miss (LRU)")
R["cache"] = {}
perlayer = {}
for C in caps:
    ml = lru(seq, C); mf = lfu(seq, C); mb = belady(seq, C)
    ms = np.concatenate([static_top(half_a, half_b, C), static_top(half_b, half_a, C)])
    rounds = (ml.reshape(-1, NL) > 0).sum(1).mean()
    R["cache"][C] = dict(lru=float(ml.mean() / K), lfu=float(mf.mean() / K), belady=float(mb.mean() / K), static=float(ms.mean() / K), rounds=float(rounds))
    perlayer[C] = ml.reshape(-1, NL)
    print(f"   {C:5d}  {100*C/10240:5.1f}%   {100*ml.mean()/K:5.1f}%  {100*mf.mean()/K:5.1f}%  {100*mb.mean()/K:5.1f}%                           {100*ms.mean()/K:5.1f}%                      {rounds:5.1f} of 40")
# warm part only (skip the first 64 tokens of each text) for LRU, to separate topic change from steady state
print("   LRU misses by position in a text (C=4096): ", end="")
ml = perlayer[4096].sum(1); pos = np.concatenate([np.arange(T[n]) for n in order])
for lo, hi in ((0, 16), (16, 64), (64, 256), (256, 1024)):
    sel = (pos >= lo) & (pos < hi); print(f"tokens {lo}-{hi}: {100*ml[sel].mean()/320:.1f}%  ", end="")
print()

# --- D. predictors ----------------------------------------------------------------------------------------------
print("\nD. how early is a layer's choice known? recall = share of the 8 experts layer l really uses that are in the guess")
LOOK = (1, 2, 4, 8)
R["look"] = {}
for a, j in enumerate(LOOK):
    row = []
    for m in (8, 12, 16, 24, 32):
        num = den = 0
        for n in names:
            pr = preds[n][:, j:, a, :m].astype(np.int32)      # (T, NL-j, m)
            tr = top[n][:, j:]
            num += (tr[..., :, None] == pr[..., None, :]).any(-1).sum(); den += tr.size
        row.append(num / den)
    R["look"][j] = row
    print(f"   layer l's router applied {j} layer(s) early (to the streams before layer l-{j}'s experts): "
          + "  ".join(f"top-{m}: {100*r:.1f}%" for m, r in zip((8, 12, 16, 24, 32), row)))
# exact-set rate at lookahead 1 with top-16
for a, j in ((0, 1), (1, 2)):
    for m in (8, 16, 32):
        num = den = 0
        for n in names:
            pr = preds[n][:, j:, a, :m].astype(np.int32); tr = top[n][:, j:]
            full = (tr[..., :, None] == pr[..., None, :]).any(-1).all(-1)
            num += full.sum(); den += full.size
        print(f"      whole set of 8 inside the top-{m} guess made {j} layer(s) early: {100*num/den:.1f}% of (token, layer) rounds")
# previous token as predictor
num = den = 0
for n in names:
    a = top[n]; num += (a[1:][..., :, None] == a[:-1][..., None, :]).any(-1).sum(); den += a[1:].size
print(f"   same layer, previous token's 8 experts as the guess: {100*num/den:.1f}%")
# early-layer per layer recall profile
a_, j = 0, 1
prof = []
for l in range(1, NL):
    num = den = 0
    for n in names:
        pr = preds[n][:, l, a_, :16].astype(np.int32); tr = top[n][:, l]
        num += (tr[..., :, None] == pr[..., None, :]).any(-1).sum(); den += tr.size
    prof.append(num / den)
print("   recall of the top-16 guess one layer early, by layer 1..39: " + " ".join(f"{100*x:.0f}" for x in prof))

# --- E. tokens per second under the measured cost model ---------------------------------------------------------
print("\nE. tokens/s from the trace under the measured read costs (demand reads, nothing overlapped with computing)")
TC = 0.0130                    # s, a token with everything in memory (77 tok/s, measured earlier on this Mac)
LAM, THETA = 0.00015, 4.05e9   # s per round with a miss; bytes/s  (fit to the measured rec1 / rec8 rounds)
for label, s in (("3-bit build (1.38 MB an expert)", 1.376e6), ("8-bit (3.4 MB)", 3.4e6), ("bf16 release (6.3 MB)", 6.29e6)):
    print(f"   {label}:")
    for C in caps:
        m = perlayer[C]                         # (tokens, NL) misses under LRU
        t = TC + (m > 0).sum(1) * LAM + m.sum(1) * s / THETA
        lat = ((m > 0).sum(1) * LAM).mean(); thr = (m.sum(1) * s / THETA).mean()
        print(f"      cache {C:5d} experts = {C*s/1e9:5.1f} GB: {1/t.mean():5.1f} tok/s  (per token: compute {TC*1e3:.0f} ms, read throughput {thr*1e3:6.1f} ms, read latency {lat*1e3:4.1f} ms; {m.sum(1).mean()*s/1e6:6.1f} MB read)")
json.dump(R, open(OUT + "/analysis.json", "w"), indent=1)
