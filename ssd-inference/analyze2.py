"""Second look at the trace: which mathematical task has the larger prize?
E1 eviction rules that use what the router says about ALL experts (not only the 8 chosen)
E2 how many experts unrelated streams share in one sweep
E3 how much of a layer's choice is fixed by the token alone (a guess available a whole token early)
E4 entropy of the stored 3-bit codes (bytes that need not be read at all)
"""
import functools, heapq, json, os, struct, sys, time, zlib
import numpy as np
print = functools.partial(print, flush=True)

OUT = "/Users/you/locals/results/ssd-research"
z = np.load(OUT + "/trace.npz")
order = ["legal_license", "chat_explain", "python_stdlib", "chat_russian", "man_tar", "chat_code", "json_config",
         "markdown_readme", "chat_json", "c_code"]
NL, E, K = 40, 256, 8
which = set(sys.argv[1:]) or {"E1", "E2", "E3", "E4"}
logits = {n: z[n + "/logits"].astype(np.float32) for n in order}
ids = {n: z[n + "/ids"] for n in order}
top = {n: np.sort(np.argpartition(-logits[n], K - 1, axis=-1)[..., :K], axis=-1) for n in order}
TOK = sum(len(v) for v in ids.values())

if "E4" in which:
    print("E4. entropy of the stored codes (layers 5 and 20, experts 0..7)")
    D = os.path.expanduser("~/models/Qwen4-35B-A3B-MLX-mixed-3-4bit")
    rows = json.load(open(OUT + "/layout.json"))
    for L in (5, 20):
        for proj in ("gate_proj", "up_proj", "down_proj"):
            for f, k, dt, sh, off, nb in rows:
                if k == f"model.language_model.layers.{L}.mlp.switch_mlp.{proj}.weight":
                    per = nb // 256
                    with open(f"{D}/{f}", "rb") as fh:
                        fh.seek(off); raw = fh.read(per * 8)
                    words = sh[2]; bits = 3 if words * 32 % 3 == 0 and (words * 32 // 3) in (2048, 512) else 4
                    b = np.unpackbits(np.frombuffer(raw, np.uint8), bitorder="little")
                    sym = b.reshape(-1, bits) @ (1 << np.arange(bits))
                    hist = np.bincount(sym, minlength=1 << bits) / sym.size
                    H0 = -(hist[hist > 0] * np.log2(hist[hist > 0])).sum()
                    pair = np.bincount(sym[:-1] * (1 << bits) + sym[1:], minlength=1 << (2 * bits)).reshape(1 << bits, 1 << bits)
                    pj = pair / pair.sum(); pc = pj / np.maximum(pj.sum(1, keepdims=True), 1e-30)
                    H1 = -(pj[pj > 0] * np.log2(pc[pj > 0])).sum()
                    zr = len(zlib.compress(raw, 6)) / len(raw)
                    print(f"   layer {L} {proj}: {bits}-bit codes, histogram {np.round(hist, 3).tolist()}  entropy {H0:.3f} bits (given the previous code {H1:.3f}); zlib keeps {100*zr:.1f}%")
                if k == f"model.language_model.layers.{L}.mlp.switch_mlp.{proj}.scales":
                    per = nb // 256
                    with open(f"{D}/{f}", "rb") as fh:
                        fh.seek(off); raw = fh.read(per * 8)
                    print(f"   layer {L} {proj} scales (bf16): zlib keeps {100*len(zlib.compress(raw, 6))/len(raw):.1f}%")

if "E2" in which:
    print("\nE2. one sweep serving B rows from B different texts: distinct experts per layer as a share of 8B")
    rng = np.random.default_rng(0)
    for B in (2, 4, 8, 10):
        vals = []
        for _ in range(400):
            names = rng.choice(order, B, replace=False)
            pos = [rng.integers(16, len(ids[n])) for n in names]
            for l in range(0, NL, 3):
                vals.append(len(np.unique(np.concatenate([top[n][p, l] for n, p in zip(names, pos)]))) / (K * B))
        print(f"   B={B:2d}: {100*np.mean(vals):.1f}% of {K*B} (= {np.mean(vals)*K*B:.1f} distinct experts a layer; 8 for one row)")

if "E3" in which:
    print("\nE3. a guess from the token alone: the experts the same token used the last time it occurred (any earlier text)")
    for key in ("token", "bigram"):
        last = {}; hit = np.zeros(NL); cov = 0; tot = 0
        for n in order:
            tk = ids[n]
            for t in range(1, len(tk)):
                kk = int(tk[t]) if key == "token" else (int(tk[t - 1]), int(tk[t]))
                tot += 1
                if kk in last:
                    cov += 1
                    hit += (top[n][t][:, :, None] == last[kk][:, None, :]).any(-1).sum(-1) / K
                last[kk] = top[n][t]
        r = hit / max(cov, 1)
        print(f"   key = {key}: seen before at {100*cov/tot:.1f}% of positions; recall there by layer group: "
              f"0-1: {100*r[:2].mean():.0f}%, 2-4: {100*r[2:5].mean():.0f}%, 5-9: {100*r[5:10].mean():.0f}%, 10-19: {100*r[10:20].mean():.0f}%, 20-39: {100*r[20:].mean():.0f}%")
        print("      by layer: " + " ".join(f"{100*x:.0f}" for x in r))

if "E1" in which:
    print("\nE1. eviction rules; miss = share of a token's 320 requests; texts one after another")
    # the request sequence and, for every step, the layer's whole probability vector
    sets = np.concatenate([(top[n] + (np.arange(NL) * E)[None, :, None]).reshape(-1, K) for n in order])
    P = []
    for n in order:
        lg = logits[n]; p = np.exp(lg - lg.max(-1, keepdims=True)); p /= p.sum(-1, keepdims=True); P.append(p.reshape(-1, E))
    P = np.concatenate(P); N = len(sets)
    layer_of = np.tile(np.arange(NL), N // NL)
    RANK = np.argsort(-P, axis=1)[:, :32]                         # top-32 experts of each step

    def run(C, rule, par):
        score = np.full(NL * E, -np.inf); cached = np.zeros(NL * E, bool); n_c = 0; miss = 0
        ema = np.zeros(NL * E)
        for i in range(N):
            l = layer_of[i]; base = l * E; cur = sets[i]
            # scores from this step's router output
            if rule == "lru":
                pass
            elif rule == "near":                                   # last time the expert was in the router's top-m
                score[base + RANK[i, :par]] = i
            elif rule == "ema":                                    # running mean of the router's probability
                ema[base: base + E] = par * ema[base: base + E] + (1 - par) * P[i]
                score[base: base + E] = ema[base: base + E]
            elif rule == "mix":                                    # recency of use, plus a credit for near misses
                score[base + RANK[i, :par[0]]] = i - par[1] * NL
            m = int((~cached[cur]).sum()); miss += m
            cached[cur] = True; n_c += m
            if rule in ("lru", "mix"): score[cur] = i
            if rule == "ema": pass
            if n_c > C:
                over = n_c - C
                s = np.where(cached, score, np.inf); s[cur] = np.inf
                out = np.argpartition(s, over)[:over]
                cached[out] = False; n_c -= over
        return miss / TOK / (NL * K)

    def belady(C):
        flat = sets.reshape(-1); n = len(flat); nxt = np.zeros(n, np.int64); last = {}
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
        return miss / TOK / (NL * K)

    rules = [("LRU", "lru", None), ("in top-12", "near", 12), ("in top-16", "near", 16), ("in top-24", "near", 24), ("in top-32", "near", 32),
             ("mean prob 0.9", "ema", 0.9), ("mean prob 0.97", "ema", 0.97), ("mean prob 0.99", "ema", 0.99),
             ("use, near-miss top-16 minus 4 tokens", "mix", (16, 4)), ("use, near-miss top-32 minus 16 tokens", "mix", (32, 16))]
    res = {}
    for C in (1024, 2048, 4096):
        t0 = time.time(); line = []
        for name, rule, par in rules:
            r = run(C, rule, par); res[f"{C}|{name}"] = r; line.append(f"{name}: {100*r:.1f}%")
        b = belady(C); res[f"{C}|best"] = b
        print(f"   C={C} ({100*C/10240:.0f}%): " + "; ".join(line) + f"; furthest next use: {100*b:.1f}%   [{time.time()-t0:.0f}s]")
    json.dump(res, open(OUT + "/analysis2.json", "w"), indent=1)
