import numpy as np, json
D = "/Users/you/locals/results/ssd-research/"
z = np.load(D + "soft3_big_kl.npz")
texts = sorted({k.split("|")[0] for k in z.keys()})
cfgs = ["bias_0.25", "bias_0.5", "bias_0.75", "bias_1.0"]
S = 16
ex = np.concatenate([z[f"{n}|exact|maxp"][S:] for n in texts])
print("positions", len(ex))
for thr in (0.99, 0.9, 0.5):
    print(f"exact maxp >= {thr}: share {100*(ex>=thr).mean():.1f}%")
for c in cfgs:
    kl = np.concatenate([z[f"{n}|{c}"][S:] for n in texts])
    mp = np.concatenate([z[f"{n}|{c}|maxp"][S:] for n in texts])
    m = ex >= 0.99
    print(f"\n{c}: total KL {kl.mean():.4f}")
    print(f"  exact>=0.99: share pos {100*m.mean():.1f}%  mean KL there {kl[m].mean():.4f}  share of KL {100*kl[m].sum()/kl.sum():.1f}%   median KL there {np.median(kl[m]):.5f}")
    for thr in (0.99, 0.9):
        m2 = mp >= thr
        print(f"  own>={thr}: share pos {100*m2.mean():.1f}%  mean KL there {kl[m2].mean():.4f}  share of KL {100*kl[m2].sum()/kl.sum():.1f}%   KL outside {kl[~m2].mean():.4f}  frac of those positions with KL>0.1: {100*(kl[m2]>0.1).mean():.2f}%  KL>1: {100*(kl[m2]>1).mean():.2f}%")
    m3 = ex >= 0.9
    print(f"  exact>=0.9: share pos {100*m3.mean():.1f}%  share of KL {100*kl[m3].sum()/kl.sum():.1f}%")
    # also without skipping the first 16
    klA = np.concatenate([z[f"{n}|{c}"] for n in texts]); exA = np.concatenate([z[f"{n}|exact|maxp"] for n in texts])
    print(f"  (no skip) exact>=0.99 share {100*(exA>=.99).mean():.1f}%  mean KL {klA[exA>=.99].mean():.4f}")
# design effect: text-clustered s.e. of mean KL vs naive
print("\nclustering by text (KL as a proxy; per-token log-loss is not saved)")
rng = np.random.default_rng(0)
for c in cfgs:
    per = [z[f"{n}|{c}"][S:] for n in texts]
    allv = np.concatenate(per); naive = allv.std() / np.sqrt(len(allv))
    sums = np.array([p.sum() for p in per]); ns = np.array([len(p) for p in per])
    bs = []
    for _ in range(4000):
        i = rng.integers(0, len(per), len(per)); bs.append(sums[i].sum() / ns[i].sum())
    boot = np.std(bs)
    # lag autocorrelation within text
    ac = []
    for lag in (1, 2, 4, 8):
        num = 0; den = 0; mu = allv.mean()
        for p in per:
            num += ((p[:-lag] - mu) * (p[lag:] - mu)).sum(); den += len(p) - lag
        ac.append(num / den / allv.var())
    # moving-block bootstrap se within-texts with block 32
    print(f"  {c}: mean KL {allv.mean():.4f} naive se {naive:.4f}  text-bootstrap se {boot:.4f}  ratio {boot/naive:.2f}  autocorr lags 1,2,4,8: " + " ".join(f"{a:.3f}" for a in ac) + f"   per-text mean KL range {min(s/n for s,n in zip(sums,ns)):.3f}..{max(s/n for s,n in zip(sums,ns)):.3f}")
