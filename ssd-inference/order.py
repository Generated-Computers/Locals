"""Known tokens (a prompt): expert reads per token for two orders of evaluation AT THE SAME cache size (LRU).
token order: token t through all 40 layers, then token t+1.  layer order: chunks of w tokens, a layer at a time.
Also: rows of one sweep taken from the same text far apart (parallel parts of one output)."""
from collections import OrderedDict
import numpy as np
OUT = "/Users/you/locals/results/ssd-research"
z = np.load(OUT + "/trace.npz")
order = ["legal_license", "python_stdlib", "man_tar", "json_config", "markdown_readme", "c_code"]     # the 1,024-token texts
NL, E, K = 40, 256, 8
top = {n: np.sort(np.argpartition(-z[n + "/logits"].astype(np.float32), K - 1, axis=-1)[..., :K], axis=-1) + (np.arange(NL) * E)[None, :, None] for n in order}

def lru(seq, C):
    c = OrderedDict(); miss = 0
    for s in seq:
        for x in s:
            if x in c: c.move_to_end(x)
            else:
                miss += 1; c[x] = 1
                if len(c) > C: c.popitem(last=False)
    return miss

def token_order(a):
    return [a[t, l].tolist() for t in range(a.shape[0]) for l in range(NL)]
def layer_order(a, w):
    out = []
    for lo in range(0, a.shape[0], w):
        for l in range(NL):
            out.append(np.unique(a[lo:lo + w, l]).tolist())      # one layer's requests of the chunk, deduplicated
    return out

print("expert reads per token, known text of 1,024 tokens, cold start, mean of 6 texts")
print("   cache (experts, GB at 3 bits) | token order | layer order, chunks of 16 / 64 / 256 / 1024")
for C in (256, 512, 1024, 2048, 4096):
    row = []
    for mode in ("tok", 16, 64, 256, 1024):
        v = []
        for n in order:
            a = top[n]; seq = token_order(a) if mode == "tok" else layer_order(a, mode)
            v.append(lru(seq, C) / a.shape[0])
        row.append(np.mean(v))
    print(f"   {C:5d} ({C*1.376/1e3:4.1f} GB) | {row[0]:6.1f} | " + " / ".join(f"{x:6.1f}" for x in row[1:]) + f"   best layer order is {row[0]/min(row[1:]):.1f}x fewer reads")

print("\nrows of one sweep from the SAME text, at least 64 tokens apart: distinct experts per layer as a share of 8B")
rng = np.random.default_rng(1)
for B in (2, 4, 8):
    vals = []
    for _ in range(300):
        n = order[rng.integers(len(order))]; a = top[n]
        pos = rng.choice(np.arange(16, a.shape[0], 64), B, replace=False)
        for l in range(0, NL, 3): vals.append(len(np.unique(a[pos, l])) / (K * B))
    print(f"   B={B}: {100*np.mean(vals):.1f}%")
