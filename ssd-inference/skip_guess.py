"""(skip_guess.py) EXACT prefetch from a guess that costs no waiting: the router of layer l + j applied to the stream
entering layer l (recorded in trace.npz for j = 1, 2, 4, stored under the layer it is for). The guess exists j layers early
whether or not the pass is waiting. The first m experts it names that are absent are prefetched as one read; the true
router then waits only for what is missing. Law of section 16.6: a + b n ms for n experts read together, one channel,
layer step 0.325 ms, LRU memory. CPU only."""
import numpy as np, json, time
from collections import OrderedDict
OUT = "/Users/you/locals/results/ssd-research"; K, E = 8, 256; A, B, TAU, ISSUE = 0.27, 0.32, 0.325, 0.5
z = np.load(OUT + "/trace.npz"); names = [k[:-7] for k in z.files if k.endswith("/logits")]; LOOK = (1, 2, 4, 8)
VAR = [("wait",)] + [("guess", j, m) for j in (1, 2, 4) for m in (8, 12, 16)]
CAPS = [26, 51, 77, 102]
acc = {(c, v): [0.0, 0, 0, 0] for c in CAPS for v in VAR}; tot = 0; rec = {(j, m): [0, 0] for j in (1, 2, 4) for m in (8, 12, 16)}
for n in names:
    lg = z[n + "/logits"]; pred = z[n + "/pred"]; T = lg.shape[0]; tot += T
    top = np.argsort(-lg.astype(np.float32), axis=-1)[..., :K]
    for (j, m) in rec:
        k = LOOK.index(j)
        for i in range(j, 40):
            rec[(j, m)][0] += T * K; rec[(j, m)][1] += int((top[:, i][:, :, None] == pred[:, i, k, :m][:, None, :]).any(-1).sum())
    for c in CAPS:
        for v in VAR:
            mems = [OrderedDict() for _ in range(40)]; a = acc[(c, v)]
            for t in range(T):
                tl = 0.0; ch = 0.0; rt = [0.0] * 40
                for i in range(40):
                    mem = mems[i]; tr = top[t, i].tolist(); r = tl + ISSUE * TAU; rt[i] = r; arr = {}
                    if v[0] == "guess" and i >= v[1]:
                        want = [int(e) for e in pred[t, i, LOOK.index(v[1]), :v[2]] if int(e) not in mem]
                        if want:
                            done = max(ch, rt[i - v[1]] - ISSUE * TAU) + A + B * len(want); ch = done      # the stream entering layer i - j exists at that layer's start
                            for e in want: arr[e] = done; mem[e] = 1
                            a[1] += len(want); a[3] += len([e for e in want if e not in tr])
                    need = [e for e in tr if e not in mem]
                    moe = max([r] + [arr[e] for e in tr if e in arr])
                    if need:
                        ch = max(ch, r) + A + B * len(need); moe = max(moe, ch); a[1] += len(need); a[2] += len(need)
                        for e in need: mem[e] = 1
                    for e in tr: mem.move_to_end(e)
                    while len(mem) > c:
                        for e in mem:
                            if e not in tr:
                                del mem[e]; break
                        else: break
                    tl = moe + (1 - ISSUE) * TAU
                a[0] += tl
print("share of a layer's true 8 named by the first m of the guess made j layers early: " + ", ".join(f"j={j} m={m}: {100*v[1]/v[0]:.0f}%" for (j, m), v in rec.items()))
out = {}
for c in CAPS:
    base = acc[(c, ("wait",))][0] / tot; print(f"memory {c} of 256: waiting {base:.1f} ms = {1000/base:.1f} tokens/s")
    for v in VAR[1:]:
        a = acc[(c, v)]; ms = a[0] / tot; out[f"{c}|j{v[1]}m{v[2]}"] = dict(ms=ms, reads=a[1] / tot, waited=a[2] / tot, wasted=a[3] / tot)
        print(f"   guess {v[1]} layers early, {v[2]:2d} named: {a[1]/tot:6.1f} reads ({a[2]/tot:5.1f} waited, {a[3]/tot:5.1f} wasted) | {ms:.1f} ms | {1000/ms:.1f} tokens/s ({base/ms:.2f}x)")
json.dump(out, open(OUT + "/skip_guess.json", "w"), indent=1)
