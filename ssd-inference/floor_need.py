"""(floor_need.py) The proved floor of Lemma (floor) in io-theory/ssd-inference.pdf on the held-out texts of surr.py:
for a memory of C = 26 experts per layer that starts empty, every schedule costs at least
max over nu of  sum_e Z0_e(nu) - nu C (T - 1),  cost = reads + mu * energy skipped. No training."""
import numpy as np, json
OUT = "/Users/you/locals/results/ssd-research"; K, E, CAP = 8, 256, 26
z = np.load(OUT + "/trace.npz"); names = [k[:-7] for k in z.files if k.endswith("/logits")]; TEST = names[1::2]
NUS = [0.0, 0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.06, 0.08, 0.12, 0.2]
res = {}
for mu in (5.0, 8.0, 12.0):
    tot = 0; fl = 0.0; nomem = 0.0
    for n in TEST:
        lg = z[n + "/logits"].astype(np.float32); g = np.exp(lg - lg.max(-1, keepdims=True)); g /= g.sum(-1, keepdims=True)
        top = np.argsort(-g, axis=-1)[..., :K]; w = np.take_along_axis(g, top, -1); w /= w.sum(-1, keepdims=True)
        p = w * w / (w * w).sum(-1, keepdims=True); P = np.zeros(g.shape, np.float64); np.put_along_axis(P, top, p.astype(np.float64), -1)
        T = P.shape[0]; tot += T
        for i in range(40):
            Q = mu * P[:, i]; named = Q > 0; best = -1e18
            for nu in NUS:
                Z = np.zeros(E); D = np.zeros(E)                      # after token T
                for t in range(T - 1, -1, -1):                        # values after token t-1 from those after token t
                    U = Z - D
                    Zn = np.where(named[t], np.minimum(Q[t] + Z, 1.0 + U), Z)
                    m = np.where(named[t], np.minimum(Q[t] + D, 1.0), D)
                    D = np.maximum(0.0, m - nu) if t > 0 else m * 0 + np.maximum(0.0, m - nu) * 0   # before token 1 the expert is absent: only Z matters
                    Z = Zn
                best = max(best, Z.sum() - nu * CAP * (T - 1))
            fl += best
    res[mu] = fl / tot
    print(f"mu {mu:g}: floor {fl/tot:.1f} per token", flush=True)
json.dump(res, open(OUT + "/floor_need.json", "w"))
