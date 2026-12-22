"""Referee: Theorem 12 (power-law gaps) by direct computation.
(1) closed forms against numerical quadrature and bisection; (2) both optima on a sample of 2e6 gaps (the foresighted
optimum = keep the shortest gaps within the occupancy budget; the blind optimum = lower convex hull over a grid of
holding times, with and without the restriction H >= 1); (3) where the hull of ALL blind rules leaves the curve."""
import numpy as np
def pi(a): return np.e if a == 1 else a ** (a / (a - 1))
print('pi:', {a: round(pi(a), 4) for a in (0.01, 0.3, 0.5, 0.7, 0.9, 0.999, 1, 1.001, 2, 5, 50)})
rng = np.random.default_rng(0)
print('alpha h | o(h) closed, quadrature | theta closed, bisection | ratio S(h)/S(theta), pi | sample: ratio const/foresight, best blind (H>=1)/const, best blind (all H)/const')
for a in (0.2, 0.5, 0.9, 1.0, 1.1, 2.0, 5.0):
    g = (1 - rng.random(2_000_000)) ** (-1 / a)          # Pareto(alpha), minimum 1
    gs = np.sort(g); cs = np.cumsum(gs)
    for h in (1.0, 1.5, 3.0, 10.0, 100.0):
        o_closed = 1 + np.log(h) if a == 1 else 1 + (h ** (1 - a) - 1) / (1 - a)
        xs = np.linspace(0, h, 400001); S = np.where(xs < 1, 1.0, np.maximum(xs, 1) ** (-a))
        o_quad = np.trapezoid(S, xs)
        th_closed = h * (np.e if a == 1 else a ** (1 / (a - 1)))
        def part(th):       # E[gamma; gamma <= th] by quadrature in log x
            if th <= 1: return 0.0
            u = np.linspace(0, np.log(th), 200001); x = np.exp(u)
            return np.trapezoid(a * x ** (-a) * x, u)    # x f(x) dx = x * a x^(-a-1) * x du
        lo, hi = 1.0, 1e12
        for _ in range(200):
            mid = np.sqrt(lo * hi)
            if part(mid) < o_closed: lo = mid
            else: hi = mid
        ratio = h ** (-a) / lo ** (-a)
        # sample
        occ_c = np.minimum(g, h).mean(); miss_c = (g > h).mean()
        kkeep = np.searchsorted(cs, occ_c * len(g), side='right'); miss_f = 1 - kkeep / len(g)
        grid = np.unique(np.concatenate([[0.0], np.geomspace(1, 1e6, 600), [h]]))
        ii = np.searchsorted(gs, grid, side='right')                         # gaps <= H
        occ = (np.concatenate([[0], cs])[ii] + grid * (len(g) - ii)) / len(g); mis = 1 - ii / len(g)
        def hull_at(mask):
            pts = sorted(zip(occ[mask], mis[mask])); hl = []
            for p in pts:
                while len(hl) >= 2 and (hl[-1][0]-hl[-2][0])*(p[1]-hl[-2][1]) - (hl[-1][1]-hl[-2][1])*(p[0]-hl[-2][0]) <= 0: hl.pop()
                hl.append(p)
            return np.interp(occ_c, [p[0] for p in hl], [p[1] for p in hl])
        print(f'{a:4} {h:6} | {o_closed:9.4f} {o_quad:9.4f} | {th_closed:12.4f} {lo:12.4f} | {ratio:7.4f} {pi(a):7.4f} | '
              f'{miss_c/miss_f:6.3f} {hull_at(grid >= 1)/miss_c:6.4f} {hull_at(grid >= 0)/miss_c:6.4f}')
print('tangent from (0,1) to the curve: the holding time h* below which mixing H=0 with H=h* beats the constant; o(h*)')
for a in (0.2, 0.5, 0.9, 1.0, 1.1, 2.0, 5.0):
    def o(h): return 1 + np.log(h) if a == 1 else 1 + (h ** (1 - a) - 1) / (1 - a)
    lo, hi = 1.0, 1e9
    f = lambda h: (1 - h ** (-a)) - a * o(h) / h        # zero at tangency
    for _ in range(200):
        mid = np.sqrt(lo * hi)
        if f(mid) < 0: lo = mid
        else: hi = mid
    cmax = 'inf' if a <= 1 else round(a / (a - 1), 3)
    print(f'  alpha={a}: h*={lo:.3f}  o(h*)={o(lo):.3f}  (occupancies attained by constants: [1, {cmax}))  price at c=1 for all blind rules: {(1 - (1 - lo ** (-a)) / o(lo)) / (a ** (a / (a - 1)) if a != 1 else np.e) ** -1 if False else ""}')
