"""Independent implementation of the floor of Theorem softfloor on the trace (vectorised over items, by rank of use)."""
import numpy as np, sys, time, json
kind = sys.argv[1] if len(sys.argv) > 1 else "default"
stage = sys.argv[2] if len(sys.argv) > 2 else "coarse"
u = np.load(f"uses_{kind}.npz"); top = u["top"].astype(np.int64); w = u["w"]; lens = u["lens"]
NT, NL, K = top.shape; E = 256; CAP = 26; C = CAP * NL
p = w * w / (w * w).sum(-1, keepdims=True)
items = (top + (np.arange(NL) * E)[None, :, None]).reshape(-1)
times = np.repeat(np.arange(NT), NL * K)
pen = p.reshape(-1)
o = np.lexsort((times, items)); it, tm, pn = items[o], times[o], pen[o]
first = np.r_[True, it[1:] != it[:-1]]
gap = np.r_[0, np.diff(tm)].astype(np.float64); gap[first] = 0
F = int(first.sum()); G = len(it) - F
print(f"kind {kind}: tokens {NT}, uses {len(it)}, F {F}, G {G}")
# exact floor F + G - K(C*N) with gaps in tokens (sum of kept gaps <= C*T), and the LP (dual) value
gs = np.sort(gap[~first]); cs = np.cumsum(gs)
for cap_tot, lab in ((C * NT, "C*T"), (C * (NT - 1.0 / NL), "C*(N-1)/L")):
    Kk = int(np.searchsorted(cs, cap_tot, side="right"))
    frac = (cap_tot - (cs[Kk - 1] if Kk else 0)) / gs[Kk] if Kk < len(gs) else 0
    print(f"  capacity {lab}: K = {Kk}, threshold gap {gs[Kk]:.0f} tokens; integer floor {(F + G - Kk)/NT:.3f}; LP/dual floor {(F + G - Kk - frac)/NT:.3f} per token")
# rank-major arrangement
starts = np.flatnonzero(first); cnt = np.diff(np.r_[starts, len(it)])
rank = np.arange(len(it)) - np.repeat(starts, cnt)
ordi = np.argsort(-cnt, kind="stable"); pos_of = np.empty(len(cnt), np.int64); pos_of[ordi] = np.arange(len(cnt))
ipos = np.repeat(pos_of, cnt)
o2 = np.lexsort((ipos, rank)); r2, i2, g2, p2 = rank[o2], ipos[o2], gap[o2], pn[o2]
rstart = np.r_[np.flatnonzero(np.r_[True, r2[1:] != r2[:-1]]), len(r2)]
assert all((i2[rstart[r]:rstart[r + 1]] == np.arange(rstart[r + 1] - rstart[r])).all() for r in range(0, len(rstart) - 1, 97))

def dual(NU, MU):
    """D[nu, mu] = sum_x V_x - nu*C*NT  (nu per token; the note's nu per cell is nu/NL, and it subtracts nu*C*(N-1)/NL, slightly less)."""
    NU = np.asarray(NU, float); MU = np.asarray(MU, float)
    n0 = rstart[1]
    a = np.ones((n0, len(NU), len(MU))); b = np.broadcast_to(p2[:n0, None, None] * MU[None, None, :], a.shape).copy()
    for r in range(1, len(rstart) - 1):
        s, e = rstart[r], rstart[r + 1]; m = e - s
        gt = np.minimum(g2[s:e, None] * NU[None, :], 1.0)[:, :, None]
        A = a[:m]; B = b[:m]
        an = np.minimum(A + gt, B + 1.0)
        np.minimum(A, B, out=B); B += p2[s:e, None, None] * MU[None, None, :]
        A[:] = an
    return np.minimum(a, b).sum(0) - NU[:, None] * C * NT

ENERGY = (0.0, 0.02, 0.05, 0.10, 0.15, 0.20)
def report(NU, MU, D, tag):
    print(f"[{tag}] grid nu {len(NU)} x mu {len(MU)}")
    out = {}
    for e in ENERGY:
        if e == 0: val = D[:, -1] if MU[-1] >= 1e8 else np.full(len(NU), -1e18); i = int(val.argmax()); out[e] = (val[i] / NT, NU[i], MU[-1])
        else:
            fin = MU < 1e8
            val = D[:, fin] - MU[None, fin] * e * NT * NL
            i, j = np.unravel_index(val.argmax(), val.shape); out[e] = (val[i, j] / NT, NU[i], MU[fin][j])
        print(f"   energy {e:4.2f}: floor {out[e][0]:6.2f} fetches per token  (nu {out[e][1]:.4f}, mu {out[e][2]:g})")
    return out

t0 = time.time()
if stage == "author":
    NU = np.array([0.0, 0.002, 0.004, 0.006, 0.008, 0.011, 0.015, 0.02, 0.03, 0.04, 0.06, 0.09, 0.14, 0.2, 0.35, 0.6, 1.0]); MU = np.array([0.5, 1, 2, 3, 5, 8, 12, 20, 40, 1e9])
    D = dual(NU, MU); print(f"{time.time()-t0:.0f}s")
    for j, mu in enumerate(MU): print(f"   mu {mu:g}: best nu {NU[D[:, j].argmax()]:.3f}  bound on reads + mu*energy per token {D[:, j].max()/NT:.2f}")
    report(NU, MU, D, "author's grid")
elif stage == "fine":
    NU = np.r_[np.linspace(0.004, 0.06, 29)]; MU = np.array([1.0, 1.5, 1.75, 2, 2.25, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 20, 24, 1e9])
    D = dual(NU, MU); print(f"{time.time()-t0:.0f}s")
    r = report(NU, MU, D, "fine grid")
    for mu in (1.0, 2, 5, 8, 12, 20):
        j = int(np.flatnonzero(MU == mu)[0]); print(f"   combined cost floor at mu {mu:g}: {D[:, j].max()/NT:.2f} (nu {NU[D[:, j].argmax()]:.4f})")
    json.dump({str(k): v for k, v in r.items()}, open(f"floor2_{kind}_fine.json", "w"))
elif stage == "local":
    for e, nus, mus in ((0.02, np.linspace(0.034, 0.046, 13), np.linspace(12, 17, 11)), (0.05, np.linspace(0.028, 0.042, 15), np.linspace(8, 11, 13)),
                        (0.10, np.linspace(0.018, 0.030, 13), np.linspace(3.5, 5.5, 17)), (0.15, np.linspace(0.008, 0.016, 17), np.linspace(1.5, 2.75, 11)),
                        (0.20, np.linspace(0.003, 0.009, 13), np.linspace(0.6, 1.6, 11))):
        D = dual(nus, mus); val = D - mus[None, :] * e * NT * NL; i, j = np.unravel_index(val.argmax(), val.shape)
        print(f"   energy {e:4.2f}: floor {val[i, j]/NT:6.2f}  (nu {nus[i]:.4f}, mu {mus[j]:.3f})  [{time.time()-t0:.0f}s]", flush=True)
    nus = np.linspace(0.020, 0.032, 25); D = dual(nus, np.array([5.0])); print(f"   combined cost floor at mu 5: {D.max()/NT:.2f} (nu {nus[D[:,0].argmax()]:.4f})")
