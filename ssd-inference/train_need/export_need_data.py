"""Export the dataset for the NEED network (report section 16.2). No training here: this only turns the recorded
router scores (trace.npz) into (features, target) arrays. Run from results/ssd-research:  python train_need/export_need_data.py
Output: train_need/need_data.npz with
  X_train, y_train, X_test, y_test   float32; one row per (token, layer, named expert)
  feature_names, train_texts, test_texts
Targets: k = the signed advantage of keeping the expert (need D = max(0, k)) at mu = 8, nu = 0.02: the quantity the
theory says to learn (io-theory/need-index.pdf). y = F, the first, cruder target: the energy share the expert carries over the next 8 tokens at its layer (0 where it is not named).
"""
import numpy as np
OUT = "/Users/you/locals/results/ssd-research"
K, E, W = 8, 256, 8
z = np.load(OUT + "/trace.npz"); names = [k[:-7] for k in z.files if k.endswith("/logits")]
TRAIN, TEST = names[0::2], names[1::2]
FEATS = ["log_score_now", "log_score_1_ago", "log_score_2_ago", "log_score_4_ago", "log1p_rank", "energy_share_now", "uses_last_4", "uses_last_16",
         "uses_last_64", "log1p_tokens_since_use", "energy_last_8", "layer", "layer_squared"]

def prep(n):
    lg = z[n + "/logits"].astype(np.float32); g = np.exp(lg - lg.max(-1, keepdims=True)); g /= g.sum(-1, keepdims=True)
    top = np.argsort(-g, axis=-1)[..., :K]; w = np.take_along_axis(g, top, -1); w /= w.sum(-1, keepdims=True)
    p = w * w / (w * w).sum(-1, keepdims=True); P = np.zeros(g.shape, np.float32); np.put_along_axis(P, top, p.astype(np.float32), -1)
    return g, top, P

def features(g, P, i):
    T = g.shape[0]; gi = np.log(g[:, i] + 1e-9); Pi = P[:, i]; used = (Pi > 0).astype(np.float32); idx = np.arange(T)
    def lag(a, k):
        o = np.zeros_like(a); o[k:] = a[:-k]; return o
    cs = np.cumsum(np.vstack([np.zeros((1, E), np.float32), used]), 0); ce = np.cumsum(np.vstack([np.zeros((1, E), np.float32), Pi]), 0)
    cnt = lambda k: cs[idx] - cs[np.maximum(idx - k, 0)]
    last = np.full(E, -1000.0); since = np.zeros((T, E), np.float32)
    for t in range(T):
        since[t] = np.minimum(t - last, 256); last[used[t] > 0] = t
    rank = np.argsort(np.argsort(-gi, axis=1), axis=1).astype(np.float32)
    f = [gi, lag(gi, 1), lag(gi, 2), lag(gi, 4), np.log1p(rank), Pi, cnt(4), cnt(16), cnt(64), np.log1p(since), ce[idx] - ce[np.maximum(idx - 8, 0)],
         np.full((T, E), i / 40.0, np.float32), np.full((T, E), (i / 40.0) ** 2, np.float32)]
    return np.stack(f, -1), ce[np.minimum(idx + 1 + W, T)] - ce[idx + 1]

MU, NU = 8.0, 0.02
def need(Pi):
    """k_t (signed advantage of keeping after token t) for every expert; the need is D = max(0, k). io-theory/need-index.pdf, Theorem 1."""
    T = Pi.shape[0]; D = np.zeros(E, np.float32); Kt = np.zeros((T, E), np.float32)
    for t in range(T - 1, -1, -1):
        m = np.where(Pi[t + 1] > 0, np.minimum(MU * Pi[t + 1] + D, 1.0), D) if t + 1 < T else D
        Kt[t] = m - NU; D = np.maximum(0.0, Kt[t])
    return Kt

def build(texts):
    X, Y, KK = [], [], []
    for n in texts:
        g, top, P = prep(n)
        for i in range(40):
            f, F = features(g, P, i)
            X.append(np.take_along_axis(f, top[:, i][..., None], 1).reshape(-1, len(FEATS))); Y.append(np.take_along_axis(F, top[:, i], 1).reshape(-1))
            KK.append(np.take_along_axis(need(P[:, i]), top[:, i], 1).reshape(-1))
    return np.concatenate(X).astype(np.float32), np.concatenate(Y).astype(np.float32), np.concatenate(KK).astype(np.float32)

Xa, ya, ka = build(TRAIN); Xb, yb, kb = build(TEST)
np.savez_compressed(OUT + "/train_need/need_data.npz", X_train=Xa, y_train=ya, X_test=Xb, y_test=yb, k_train=ka, k_test=kb, mu=MU, nu=NU, feature_names=np.array(FEATS), train_texts=np.array(TRAIN), test_texts=np.array(TEST))
print("train", Xa.shape, "test", Xb.shape, "mean F", float(ya.mean()), "variance", float(ya.var()))
