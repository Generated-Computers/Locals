"""(surr.py) A SMALL SURROGATE FOR FORESIGHT. When an expert is asked for and absent, the rule would like to know how
much it will be needed in the next W tokens: F = sum of its energy shares at the cells of the next W tokens that name it.
A small network estimates F from what is in memory already: the router's scores of that expert now and at the last
tokens, how often and how recently it was used, the layer. No model is run ahead.

Data: trace.npz (router logits of all 256 experts, 8,061 tokens, 10 texts). Fitted on 5 texts, judged on the other 5.
Rules compared on the held-out texts, LRU memory of 26 experts per layer, cost = reads + mu * energy skipped per token:
  none      read iff mu * p > 1
  net       read iff mu * (p + F_hat) > 1 + HOLD   (keeping it has a price)
  true F    the same with the true F
  planned   ra_policy's rule with the exact requests of the next W tokens (the perfect prediction of section 14)
"""
import sys, json
import numpy as np
from collections import OrderedDict
from ra_policy import LayerMemory, INF

OUT = "/Users/you/locals/results/ssd-research"
K, E, W, CAP = 8, 256, 8, 26
z = np.load(OUT + "/trace.npz"); names = [k[:-7] for k in z.files if k.endswith("/logits")]
TRAIN = names[0::2]; TEST = names[1::2]
rng = np.random.default_rng(0)


def prep(n):
    lg = z[n + "/logits"].astype(np.float32); T, NL, _ = lg.shape
    g = np.exp(lg - lg.max(-1, keepdims=True)); g /= g.sum(-1, keepdims=True)                 # (T, NL, 256)
    top = np.argsort(-g, axis=-1)[..., :K]; w = np.take_along_axis(g, top, -1); w /= w.sum(-1, keepdims=True)
    p = w * w / (w * w).sum(-1, keepdims=True)
    P = np.zeros((T, NL, E), np.float32); np.put_along_axis(P, top, p.astype(np.float32), -1)   # energy share where named, else 0
    return g, top, p, P


def features(g, P, i):
    """For layer i: (T, 256, n_feat) describing each expert at each token from the past and present only, and F (T, 256)."""
    T = g.shape[0]; gi = np.log(g[:, i] + 1e-9); Pi = P[:, i]; used = (Pi > 0).astype(np.float32)
    def lagged(a, k):
        out = np.zeros_like(a); out[k:] = a[:-k]; return out
    cs = np.cumsum(np.vstack([np.zeros((1, E), np.float32), used]), 0)
    def count(k): return cs[np.arange(T)] - cs[np.maximum(np.arange(T) - k, 0)]                 # uses in the previous k tokens
    last = np.full(E, -1000.0); since = np.zeros((T, E), np.float32)
    for t in range(T):
        since[t] = np.minimum(t - last, 256); last[used[t] > 0] = t
    cse = np.cumsum(np.vstack([np.zeros((1, E), np.float32), Pi]), 0)
    en8 = cse[np.arange(T)] - cse[np.maximum(np.arange(T) - 8, 0)]
    rank = np.argsort(np.argsort(-gi, axis=1), axis=1).astype(np.float32)
    f = [gi, lagged(gi, 1), lagged(gi, 2), lagged(gi, 4), np.log1p(rank), Pi, count(4), count(16), count(64), np.log1p(since), en8,
         np.full((T, E), i / 40.0, np.float32), np.full((T, E), (i / 40.0) ** 2, np.float32)]
    F = np.zeros((T, E), np.float32)
    fut = np.cumsum(np.vstack([np.zeros((1, E), np.float32), Pi]), 0)
    idx = np.arange(T); F = fut[np.minimum(idx + 1 + W, T)] - fut[idx + 1]
    return np.stack(f, -1), F


# ---- training set: every cell's 8 named experts (present or not)
Xs, Ys = [], []
DATA = {}
for n in names:
    g, top, p, P = prep(n); DATA[n] = (g, top, p, P)
    if n in TRAIN:
        for i in range(0, 40, 2):
            f, F = features(g, P, i)
            sel = np.take_along_axis(f, top[:, i][..., None], 1).reshape(-1, f.shape[-1]); y = np.take_along_axis(F, top[:, i], 1).reshape(-1)
            keep = rng.random(len(y)) < 0.5
            Xs.append(sel[keep]); Ys.append(y[keep])
X = np.concatenate(Xs); Y = np.concatenate(Ys)
mu_x = X.mean(0); sd_x = X.std(0) + 1e-6
print(f"fitting on {len(Y)} examples from {TRAIN}; mean future energy {Y.mean():.3f}", flush=True)

import mlx.core as mx, mlx.nn as nn, mlx.optimizers as optim


class Net(nn.Module):
    def __init__(self, d, h=64):
        super().__init__(); self.a = nn.Linear(d, h); self.b = nn.Linear(h, h); self.c = nn.Linear(h, 1)
    def __call__(self, x): return nn.softplus(self.c(nn.gelu(self.b(nn.gelu(self.a(x))))))[:, 0]


net = Net(X.shape[1]); opt = optim.Adam(learning_rate=2e-3)
Xn = mx.array(((X - mu_x) / sd_x).astype(np.float32)); Yn = mx.array(Y)
loss_fn = lambda m, x, y: ((m(x) - y) ** 2).mean()
step = nn.value_and_grad(net, loss_fn)
for ep in range(6):
    perm = mx.array(rng.permutation(len(Y)))
    for b in range(0, len(Y), 4096):
        ix = perm[b: b + 4096]; l, gr = step(net, Xn[ix], Yn[ix]); opt.update(net, gr); mx.eval(net.parameters(), opt.state)
    print(f"   epoch {ep}: fit error {loss_fn(net, Xn[:200000], Yn[:200000]).item():.4f} (variance of F {float(Y.var()):.4f})", flush=True)
nparams = sum(v.size for _, v in __import__('mlx.utils', fromlist=['tree_flatten']).tree_flatten(net.parameters()))
print(f"the network has {nparams} parameters", flush=True)


def predict(f):
    T = f.shape[0]
    return np.array(net(mx.array(((f.reshape(-1, f.shape[-1]) - mu_x) / sd_x).astype(np.float32)))).reshape(T, E)


def run(rule, mu, hold, ev=False):
    reads = 0; energy = 0.0; tot = 0; corr = []
    for n in TEST:
        g, top, p, P = DATA[n]; T = g.shape[0]; tot += T
        for i in range(40):
            ti = top[:, i]; pi = p[:, i]
            if rule == "planned":
                lm = LayerMemory(CAP, mu, 0.03)
                for t in range(T): lm.step(ti[t].tolist(), pi[t].tolist(), ti[t + 1: t + 1 + W], pi[t + 1: t + 1 + W])
                reads += lm.reads; energy += lm.energy; continue
            f, F = features(g, P, i)
            V = F if rule == "true" else predict(f) if rule == "net" else np.zeros_like(F)
            Gi = g[:, i]
            if rule == "net": corr.append(np.corrcoef(np.take_along_axis(V, ti, 1).ravel(), np.take_along_axis(F, ti, 1).ravel())[0, 1])
            mem = OrderedDict()
            for t in range(T):
                tr = ti[t].tolist(); fetch = []; anyk = False
                for j in range(K):
                    e = tr[j]
                    if e in mem: mem.move_to_end(e); anyk = True
                    elif mu * (pi[t, j] + V[t, e]) > 1.0 + (hold if rule != "none" else 0.0): fetch.append(e); anyk = True
                    else: energy += pi[t, j]
                if not anyk:
                    j = int(np.argmax(pi[t])); fetch.append(tr[j]); energy -= pi[t, j]
                for e in fetch: mem[e] = 1
                reads += len(fetch)
                while len(mem) > CAP:
                    if ev:                                   # evict the held expert with the least estimated need (not one named now)
                        cand = [e for e in mem if e not in tr]
                        if not cand: break
                        del mem[min(cand, key=lambda e: V[t, e])]; continue
                    for e in mem:
                        if e not in tr:
                            del mem[e]; break
                    else: break
    return dict(rule=rule + ("+evict" if ev else ""), mu=mu, hold=hold, reads=reads / tot, energy=energy / tot / 40, cost=reads / tot + mu * energy / tot, corr=float(np.mean(corr)) if corr else None)


res = []
for mu in (5.0, 8.0, 12.0):
    base = run("none", mu, 0.0); plan = run("planned", mu, 0.0)
    best = {}
    for rule in ("true", "net", "true+evict", "net+evict"):
        for hold in (0.0, 0.25, 0.5, 1.0, 2.0):
            r = run(rule.split("+")[0], mu, hold, ev="+" in rule); res.append(r)
            if rule not in best or r["cost"] < best[rule]["cost"]: best[rule] = r
    res += [base, plan]
    gain = base["cost"] - plan["cost"]
    print(f"mu {mu:g}: none {base['reads']:.1f} reads, energy {base['energy']:.3f}, cost {base['cost']:.1f} | planned with the true next {W} tokens: {plan['reads']:.1f}, {plan['energy']:.3f}, cost {plan['cost']:.1f}", flush=True)
    for rule in ("true", "net", "true+evict", "net+evict"):
        b = best[rule]
        print(f"   {rule:10s}: {b['reads']:.1f} reads, energy {b['energy']:.3f}, cost {b['cost']:.1f} (hold {b['hold']}) = {100*(base['cost']-b['cost'])/gain:.0f}% of the planned rule's gain"
              + (f"; correlation of the estimate with the true F on the named experts {b['corr']:.2f}" if b["corr"] else ""), flush=True)
json.dump(res, open(OUT + "/surr.json", "w"), indent=1, default=float)
