"""Event simulation on the trace: one read channel (an expert takes s/THETA seconds, one at a time), a cache of C
experts, a layer step takes TAU once its 8 experts are in memory. Policies differ in what they know early.

  demand      : reads start when the layer's router has run (what section E of analyze.py assumes), LRU
  look1/..    : at the start of layer l's step the guesses for l+1 (.. l+J) made from the streams there are known;
                missing guessed experts are queued behind any demand read; LRU, guessed and in-flight items pinned
  oracle J    : the true sets of the next J steps are known (perfect lookahead), eviction by LRU
  bound       : max(compute, bytes of the furthest-next-use misses / THETA): no policy can beat it
"""
import heapq, sys, json
from collections import OrderedDict
import numpy as np
import mlx.core as mx

x = mx.random.normal((4, 256)); a = np.array(mx.argpartition(-x, kth=31, axis=-1)[..., :32]); b = np.argsort(-np.array(x), -1)[..., :32]
print("MLX argpartition output is in score order:", bool((a == b).all()), flush=True)

OUT = "/Users/you/locals/results/ssd-research"
z = np.load(OUT + "/trace.npz")
order = ["legal_license", "chat_explain", "python_stdlib", "chat_russian", "man_tar", "chat_code", "json_config",
         "markdown_readme", "chat_json", "c_code"]
NL, E, K = 40, 256, 8
LOOK = (1, 2, 4, 8)
sets, guess = [], {j: [] for j in LOOK}
for n in order:
    lg = z[n + "/logits"].astype(np.float32)
    top = np.argpartition(-lg, K - 1, axis=-1)[..., :K] + (np.arange(NL) * E)[None, :, None]
    sets.append(top.reshape(-1, K))
    pr = z[n + "/pred"].astype(np.int64)                         # (T, NL, 4, 32): guess FOR layer l made j early
    for a_, j in enumerate(LOOK):
        g = pr[:, :, a_, :] + (np.arange(NL) * E)[None, :, None]
        g[:, :j] = -1                                            # no guess exists for the first j layers of a token
        guess[j].append(g.reshape(-1, 32))
sets = np.concatenate(sets); guess = {j: np.concatenate(v) for j, v in guess.items()}
N = len(sets); TOK = N // NL
TC = 0.0130; TAU = TC / NL


def run(C, s, theta, mode, m=16, J=1, lam=0.00015):
    """returns (seconds per token, experts read per token, wasted reads per token)"""
    rd = s / theta
    cache = OrderedDict()            # item -> ready time (LRU order)
    pinned_until = {}
    free_at = 0.0                    # when the channel is next free
    now = 0.0; reads = 0; used_pref = set(); wasted = 0; pref = set()
    setl = sets.tolist()
    gl = {j: guess[j].tolist() for j in LOOK} if mode.startswith("look") else None

    def evict(protect):
        nonlocal wasted
        while len(cache) > C:
            for y in cache:
                if y not in protect:
                    if y in pref:
                        pref.discard(y); wasted += 1
                    del cache[y]; break
            else:
                break

    def fetch(xs, start, protect):
        """queue reads of xs on the channel from time `start`; returns the time the last one is in memory"""
        nonlocal free_at, reads
        t = max(free_at, start)
        for x in xs:
            t += rd; cache[x] = t; reads += 1
        free_at = t
        evict(protect)
        return t

    for i in range(N):
        cur = setl[i]; protect = set(cur)
        # what is known at the start of this step: the true set, and guesses for later steps
        miss = [x for x in cur if x not in cache]
        ready = now
        if miss:
            # a demand read goes first; one read already under way finishes first (not preempted)
            t = fetch(miss, now + (lam if mode == "demand" else 0.0), protect); ready = max(ready, t)
        for x in cur:
            if x in cache:
                ready = max(ready, cache[x]); cache.move_to_end(x)
                if x in pref: pref.discard(x)
        if mode.startswith("look"):
            for j in LOOK[: J]:
                if i + j < N and (i % NL) + j < NL:
                    g = [x for x in gl[j][i + j][:m] if x >= 0 and x not in cache]
                    if g and free_at < now + (j + 1) * TAU:          # only if it can arrive in time to matter
                        g = g[: max(1, int(((now + (j + 1) * TAU) - max(free_at, now)) / rd) + 1)]
                        for x in g: pref.add(x)
                        fetch(g, now, protect | set(g))
        elif mode == "oracle":
            for j in range(1, J + 1):
                if i + j < N:
                    g = [x for x in setl[i + j] if x not in cache]
                    if g:
                        fetch(g, now, protect | set(g))
        now = ready + TAU
    return now / TOK, reads / TOK, wasted / TOK


def belady_misses(C):
    flat = sets.reshape(-1); n = len(flat); nxt = np.full(n, 0, np.int64); last = {}
    for i in range(n - 1, -1, -1):
        v = int(flat[i]); nxt[i] = last.get(v, n + 1 + i); last[v] = i
    c = {}; heap = []; miss = 0; fl = flat.tolist(); nx = nxt.tolist()
    for i in range(n):
        v = fl[i]
        if v not in c:
            miss += 1
            if len(c) >= C:
                while True:
                    u, y = heapq.heappop(heap)
                    if y in c and c[y] == -u:
                        del c[y]; break
        c[v] = nx[i]; heapq.heappush(heap, (-nx[i], v))
    return miss / TOK


THETA = 4.05e9
res = {}
for label, s in (("3-bit build, 1.38 MB an expert", 1.376e6), ("8-bit, 3.4 MB", 3.4e6), ("bf16, 6.3 MB", 6.29e6)):
    print(f"\n{label}: one read = {s/THETA*1e3:.2f} ms = {s/THETA/TAU:.2f} layer steps", flush=True)
    print("   cache (experts, GB) | demand LRU | guess 1 layer early, top-8 / top-16 / top-32 | guesses 1+2 early top-16 | true next set known 1 / 2 / 4 steps early | bound")
    for C in (512, 1024, 2048, 3072, 4096, 6144):
        row = []
        row.append(run(C, s, THETA, "demand"))
        for m in (8, 16, 32): row.append(run(C, s, THETA, "look", m=m, J=1))
        row.append(run(C, s, THETA, "look", m=16, J=2))
        for J in (1, 2, 4): row.append(run(C, s, THETA, "oracle", J=J))
        bm = belady_misses(C); bound = max(TC, bm * s / THETA)
        res[f"{label}|{C}"] = dict(rows=row, belady=bm, bound=bound)
        f = lambda r: f"{1/r[0]:5.1f}"
        print(f"   {C:5d} {C*s/1e9:5.1f} GB | {f(row[0])} | {f(row[1])} / {f(row[2])} / {f(row[3])} | {f(row[4])} | {f(row[5])} / {f(row[6])} / {f(row[7])} | {1/bound:5.1f}   tok/s"
              f"   [reads per token: demand {row[0][1]:.1f}, top-16 guess {row[2][1]:.1f} (wasted {row[2][2]:.1f}), furthest-next-use {bm:.1f}]", flush=True)
json.dump(res, open(OUT + "/sim.json", "w"), indent=1)
