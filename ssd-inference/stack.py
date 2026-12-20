"""Per-layer LRU stack distances of the trace: is the distribution decreasing (the case where LRU is the best
online rule for independent stack distances), and how much do past distances say about the next one?
Also: reads per token when a prompt is evaluated a layer at a time in chunks of w tokens (order of evaluation)."""
import numpy as np
OUT = "/Users/you/locals/results/ssd-research"
z = np.load(OUT + "/trace.npz")
order = ["legal_license", "chat_explain", "python_stdlib", "chat_russian", "man_tar", "chat_code", "json_config", "markdown_readme", "chat_json", "c_code"]
NL, E, K = 40, 256, 8
top = {n: np.sort(np.argpartition(-z[n + "/logits"].astype(np.float32), K - 1, axis=-1)[..., :K], axis=-1) for n in order}
hist = np.zeros(E + 1); pairs = []
for l in range(NL):
    stack = list(range(E))                     # most recent first
    for n in order:
        a = top[n][:, l]
        for t in range(len(a)):
            ds = sorted(stack.index(e) for e in a[t].tolist())
            for d in ds: hist[d] += 1
            pairs.append((np.mean(ds), None))
            for e in a[t].tolist():
                stack.remove(e)
            stack[0:0] = a[t].tolist()
p = hist / hist.sum()
blocks = [(0, 8), (8, 16), (16, 32), (32, 64), (64, 128), (128, 256)]
print("LRU stack distance of a request within its layer (0 = most recent), share of requests and density per position:")
for lo, hi in blocks:
    print(f"   positions {lo:3d}-{hi-1:3d}: {100*p[lo:hi].sum():5.1f}% of requests, {100*p[lo:hi].mean():.3f}% per position")
sm = np.convolve(p[:256], np.ones(8) / 8, mode="valid")
print("   density smoothed over 8 positions is decreasing:", bool((np.diff(sm[::8]) <= 1e-9).all()))
m = np.array([x for x, _ in pairs]).reshape(NL, -1)
c = np.mean([np.corrcoef(m[l, :-1], m[l, 1:])[0, 1] for l in range(NL)])
print(f"   correlation between a token's mean stack distance and the next token's (same layer): {c:.3f}")
print("\nOrder of evaluation for a known prompt: a layer at a time over chunks of w tokens; expert reads per token with NO cache")
for w in (1, 4, 16, 64, 256, 1024):
    vals = []
    for n in order:
        a = top[n]
        for lo in range(0, len(a) - w + 1, w):
            vals.append(sum(len(np.unique(a[lo:lo + w, l])) for l in range(NL)) / w)
    if vals:
        r = np.mean(vals); print(f"   w={w:5d}: {r:6.1f} experts per token ({r*1.376:6.1f} MB; read time {r*0.34:6.2f} ms a token; I/O alone allows {1000/(r*0.34):6.0f} tokens/s)")
