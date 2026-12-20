import json, numpy as np
th = json.load(open("rules2_theta.json")); sk = json.load(open("rules2_ski.json"))
# interpolated rule row
pts = sorted((v[1], v[0]) for k, v in th.items() if k.endswith("_top"))
xs = [a for a, _ in pts]; ys = [b for _, b in pts]
print("rule points (energy, reads):", [(round(a, 4), round(b, 2)) for a, b in pts])
fl_note = {0.0: 53.3, 0.02: 36.1, 0.05: 23.2, 0.10: 10.5, 0.15: 4.5}; fl_fine = {0.0: 53.57, 0.02: 36.31, 0.05: 23.47, 0.10: 10.91, 0.15: 4.63}
for e in (0.0, 0.02, 0.05, 0.10, 0.15):
    r = float(np.interp(e, xs, ys))
    # extrapolation from the four quoted points only
    q = [(0.027, 80.5), (0.056, 64.4), (0.097, 45.9), (0.145, 28.6)]
    r4 = float(np.interp(e, [a for a, _ in q], [b for _, b in q])) if q[0][0] <= e <= q[-1][0] else None
    if e > 0.145: r4 = q[-1][1] + (e - q[-1][0]) * (q[-1][1] - q[-2][1]) / (q[-1][0] - q[-2][0])
    print(f"energy {e:4.2f}: rule (all measured points) {r:6.2f}; from the four quoted points {r4 if r4 is None else round(r4, 2)}; ratio to the note's floor {r/fl_note[e]:.2f}, to the finer floor {r/fl_fine[e]:.2f}")
print()
floor_mu = {1: 9.89, 2: 16.62, 5: 30.79, 8: 39.39, 12: 45.72, 20: 50.31}
allr = {**{k: v for k, v in th.items()}, **sk}
for mu in (1, 2, 5, 8, 12, 20):
    best = {}
    for k, (r, e) in allr.items():
        fam = "theta_top" if k.endswith("_top") else "theta_notop" if k.endswith("_notop") else "ski_W" + k.split("_")[2]
        c = r + mu * e * 40
        if fam not in best or c < best[fam][0]: best[fam] = (c, k)
    print(f"mu {mu}: floor {floor_mu[mu]:.2f}; best combined cost per family: " + "; ".join(f"{f} {c:.1f} ({k}) x{c/floor_mu[mu]:.2f}" for f, (c, k) in best.items()))
print("\nall combined costs at mu = 5 (reads + 5*40*energy per cell):")
for k, (r, e) in allr.items(): print(f"   {k:22s} {r:6.1f} + {5*40*e:5.1f} = {r + 200*e:6.1f}")
