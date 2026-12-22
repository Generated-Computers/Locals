import numpy as np, itertools, random, json
D = "/Users/you/locals/results/ssd-research/"
# Proposition rd(c) by enumeration
rng = random.Random(3); bad = 0; n = 0
for _ in range(20000):
    E = rng.randint(3, 8); k = rng.randint(1, E - 1); beta = rng.choice([0.1, 0.5, 1.0, 3.0])
    g = np.array([rng.choice([0.05, 0.1, 0.1, 0.2, 0.4]) * (1 if rng.random() < 0.5 else rng.random()) for _ in range(E)]); g /= g.sum()
    Z = {e for e in range(E) if rng.random() < 0.4}
    lg = np.log(g); best = sorted(lg)[-k:]; mx = sum(best)
    cost = lambda B: len(set(B) - Z) + (mx - sum(lg[list(B)])) / beta
    opt = min(cost(B) for B in itertools.combinations(range(E), k))
    sc = lg + beta * np.array([e in Z for e in range(E)]); B = np.argsort(-sc)[:k]
    n += 1; bad += cost(B) > opt + 1e-9
print("prop rd(c): cases", n, "where the biased top-k is not a minimiser:", bad)
z = np.load(D + "soft3_big_kl.npz"); texts = sorted({k.split("|")[0] for k in z.keys()})
ex = np.concatenate([z[f"{n}|exact|maxp"][16:] for n in texts])
for c in ("bias_0.25", "bias_0.5", "bias_0.75", "bias_1.0"):
    kl = np.concatenate([z[f"{n}|{c}"][16:] for n in texts]); print(c, "KL where exact >= 0.99: %.5f" % kl[ex >= 0.99].mean(), " share of positions with exact<0.9: %.3f" % (ex < 0.9).mean())
# first-token reads are forced: share of the table's fetch counts
lens = [len(z[f"{n}|exact"]) for n in texts]; print("forced first-token fetches per token of text: %.3f" % (44 * 320 / sum(lens)))
# cold start on the Section-6 trace, exact LRU 26 a layer, texts cut at 512: share of fetches in the first 16 tokens
from collections import OrderedDict
u = np.load("uses_default.npz"); top = u["top"]; lens6 = u["lens"]; b = np.r_[0, np.cumsum(lens6)]
tot = cold = ntok = 0
for i in range(len(lens6)):
    T = min(512, lens6[i]); ntok += T
    for l in range(40):
        lru = OrderedDict(); tl = top[b[i]:b[i] + T, l].tolist()
        for t in range(T):
            for e in tl[t]:
                if e in lru: lru.move_to_end(e)
                else:
                    tot += 1; cold += t < 16; lru[e] = 1
            while len(lru) > 26: lru.popitem(last=False)
print("Section-6 trace cut at 512 tokens, exact LRU 26/layer: %.1f fetches per token, of which %.1f in the first 16 tokens of a text (%.1f%%)" % (tot / ntok, cold / ntok, 100 * cold / tot))
