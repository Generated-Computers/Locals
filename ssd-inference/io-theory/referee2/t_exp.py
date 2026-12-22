import json, numpy as np
D = "/Users/you/locals/results/ssd-research/"
d = json.load(open(D + "expfunc.json")); L = sorted(d, key=int)
cos = np.array([d[l]["cos_top8"] for l in L]); cn = np.array([d[l]["cos_8_vs_next8"] for l in L])
r2 = np.array([d[l]["r2"] for l in L]); drop = np.array([d[l]["drop"] for l in L]); sn = np.array([d[l]["sub_next"] for l in L]); sb = np.array([d[l]["sub_best"] for l in L]); mix = np.array([d[l]["mix"] for l in L])
nrm = np.array([d[l]["norm"] for l in L])
print("layers", L)
print("cos_top8: all-layer mean %.4f; without first %.4f; first %.3f; min %.4f max(excl first) %.4f" % (cos.mean(), cos[1:].mean(), cos[0], cos.min(), cos[1:].max()))
print("r2 first layer: min %.3f max %.3f; other layers: min %.4f max %.4f" % (r2[0].min(), r2[0].max(), r2[1:].min(), r2[1:].max()))
print("r2 by layer (min..max over ranks):", [(l, round(a.min(), 3), round(a.max(), 3)) for l, a in zip(L, r2)])
print("rank 8: drop mean %.4f (excl first %.4f); sub_next mean %.4f (excl first %.4f); ratio of means %.3f; per-layer ratio min %.3f max %.3f" % (drop[:, 7].mean(), drop[1:, 7].mean(), sn[:, 7].mean(), sn[1:, 7].mean(), sn[:, 7].mean() / drop[:, 7].mean(), (sn[:, 7] / drop[:, 7]).min(), (sn[:, 7] / drop[:, 7]).max()))
print("ratio sub_next/drop by rank (mean over layers):", np.round((sn / drop).mean(0), 3))
print("ratio sub_best/drop by rank:", np.round((sb / drop).mean(0), 3), " mix/drop:", np.round((mix / drop).mean(0), 4))
print("drop by rank (mean over layers):", np.round(drop.mean(0), 3))
print("norm of an expert's output by rank, relative to rank 1 (mean over layers):", np.round((nrm / nrm[:, :1]).mean(0)[[0, 3, 7, 8, 15, 31]], 3))
print("norm ratio 9th/8th by layer:", np.round(nrm[:, 8] / nrm[:, 7], 3))
j = json.load(open(D + "soft3_drop.json"))
for k in ("bias_0.25", "bias_0.5", "bias_1.0", "drop_0.11", "drop_0.12", "drop_0.11_plain", "drop_0.14_plain"):
    o = j[k]; print(f"{k:16s} reads {o['reads']:.2f} energy {o['energy']:.4f} dnll {o['dnll']:+.4f} +- {o['se']:.4f} kl {o['kl']:.4f} agree {100*o['agree']:.1f}%")
