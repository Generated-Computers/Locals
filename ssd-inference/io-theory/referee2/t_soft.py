import numpy as np, json
D = "/Users/you/locals/results/ssd-research/"
for fn in ("soft.json", "soft_v1.json"):
    j = json.load(open(D + fn))
    ks = list(j)
    print(fn, len(ks), ks[:3], list(j[ks[0]].keys()))
    texts = sorted({k.split("|")[0] for k in ks}); cfg = sorted({"|".join(k.split("|")[1:]) for k in ks})
    for c in cfg:
        rows = [j[f"{n}|{c}"] for n in texts]
        if "nll" in rows[0]:
            d = np.array([r["nll"] - r["nll0"] for r in rows])
            extra = f" dnll per text {np.round(d,3)} mean {d.mean():+.4f} between-text se {d.std(ddof=1)/np.sqrt(len(d)):.4f}"
        else: extra = ""
        print(f"  {c:16s} reads {np.mean([r['reads'] for r in rows]):6.1f} lru {np.mean([r['lru_reads'] for r in rows]):6.1f} agree {100*np.mean([r['agree'] for r in rows]):.1f}% kl {np.mean([r['kl'] for r in rows]):.4f}" + extra)
print()
for fn in ("soft2_layers.json", "soft2_alloc.json", "soft2_mass.json", "soft2_gate.json", "soft2_none.json"):
    j = json.load(open(D + fn))
    print(fn, [k for k in j][:6], list(j[list(j)[0]].keys()) if isinstance(j[list(j)[0]], dict) else "")
j = json.load(open(D + "soft2_layers.json"))
kl = np.array([j[f"only_{i:02d}"]["kl"] for i in range(40)])
rd = np.array([j[f"only_{i:02d}"]["reads"] for i in range(40)])
lru = j["only_00"]["lru"]
print("one layer biased: which beta? KL first layer %.4f; mean first ten %.4f; mean last ten %.4f; mean last three %.4f" % (kl[0], kl[:10].mean(), kl[-10:].mean(), kl[-3:].mean()))
print("ratios: first layer/last ten %.2f; first ten/last ten %.2f; first/last three %.2f; first ten / last three %.2f" % (kl[0]/kl[-10:].mean(), kl[:10].mean()/kl[-10:].mean(), kl[0]/kl[-3:].mean(), kl[:10].mean()/kl[-3:].mean()))
sav = lru - rd
print("reads saved per layer biased: first %.2f first ten %.2f last ten %.2f; KL per read saved: first %.4f first ten %.4f last ten %.4f" % (sav[0], sav[:10].mean(), sav[-10:].mean(), kl[0]/sav[0], (kl[:10]/sav[:10]).mean(), (kl[-10:]/sav[-10:]).mean()))
print("lru", lru, "per-layer lru", np.round(j["_lru_per_layer"],2)[:5], "...")
