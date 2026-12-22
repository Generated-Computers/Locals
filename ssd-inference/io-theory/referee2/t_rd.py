import numpy as np, json
D = "/Users/you/locals/results/ssd-research/"
j = json.load(open(D + "soft3_big.json"))
z = np.load(D + "soft3_big_kl.npz")
keys = list(z.keys())
texts = sorted({k.split("|")[0] for k in keys})
cfgs = [c for c in j]
print("texts", len(texts), "configs", cfgs)
print("sample keys", keys[:8])
lens = {n: len(z[f"{n}|exact"]) for n in texts}
print("total tokens", sum(lens.values()), "max len", max(lens.values()), "min len", min(lens.values()))
print("positions after skipping 16:", sum(l - 16 for l in lens.values()), " nll terms (T-1 each):", sum(l - 1 for l in lens.values()))
print("\nTable tab:rd")
r0 = j["exact"]["reads"]
for c in cfgs:
    o = j[c]
    kl = np.concatenate([z[f"{n}|{c}"][16:] for n in texts])
    print(f"{c:10s} reads {o['reads']:.2f} ratio {r0/o['reads']:.3f} dnll {o['dnll']:+.4f} se {o['se']:.4f} nll {o['nll']:.4f} (nll-nll0 {o['nll']-j['exact']['nll']:+.4f}) KL json {o['kl']:.4f} KL npz {kl.mean():.4f} agree {100*o['agree']:.2f}% changed {o['changed']:.3f} ({100*o['changed']/8:.1f}%) energy {o['energy']:.4f} tok/s {1000/(13+0.34*o['reads']):.2f}")
print("tok/s all in memory", 1000/13)
