"""diag_check.py: independent exact check of a cover of a (noise, density) rectangle by weight-function boxes.

It shares no code with the search (diag_search.py, diag_box.py, diag_ipm.c).  For every box [e1,e2] x [d1,d2] listed as
  VERIFIED e1 e2 d1 d2 m <m> c <c> C <C> file <weightfile> ...
it checks, in exact rational arithmetic:
 (L) w(mu) >= mu(?) and (U) w(mu) <= C mu(?) for every shift-invariant mu: no cycle of positive weight in the de Bruijn
     graph on words of length m-1 with edge weights [z_1=?] - a(z), resp. a(z) - C[z_1=?];
 (D) for every (eps,d) in the box: no cycle of positive weight with edge weights (words y of length m+1)
       phi_y = sum_z a(z) P(y -> z) - a(y_1..y_m) + (c/m) sum_i P(z_i = ?),
     where phi_y(eps,d) is a polynomial of degree <= m in eps and in d, obtained here by exact interpolation on an
     (m+1) x (m+1) grid of the box, and bounded on the box by its largest Bernstein coefficient.
It also checks that the boxes cover the rectangle, and prints the smallest rate c/C.
The cycle test is Bellman-Ford (a positive cycle exists iff the longest walks still improve after n rounds).
usage: python3 -I diag_check.py e_lo e_hi d_lo d_hi logfile [logfile ...]
For Lemma "the cover":
  python3 -I diag_check.py 1/50 11/50 41/125 101/200 diag_cover/noise_010_022/cover.log \
      diag_cover/noise_005_010/cover.log diag_cover/noise_002_005/cover.log
"""
import sys, os, re, itertools
from fractions import Fraction as Fr
from math import comb


def step_probs(L, B, eps, d):
    """probabilities of the outputs 0, 1, ? of one site with left input L and lower input B."""
    p0 = eps * d          # firm: reads a one, gives 0
    pn = eps * (1 - d)    # reads a zero: NOT of the left input
    pk = 1 - eps          # keeps: Kleene NOR
    out = {0: Fr(0), 1: Fr(0), 2: Fr(0)}
    if L == 1 or B == 1:
        out[0] += pk
    elif L == 0 and B == 0:
        out[1] += pk
    else:
        out[2] += pk
    out[0] += p0
    out[{0: 1, 1: 0, 2: 2}[L]] += pn
    return out


def phi_value(a, m, c, y, eps, d):
    probs = [step_probs(y[i - 1], y[i], eps, d) for i in range(1, m + 1)]
    tot = Fr(0)
    for z, az in a.items():
        p = Fr(1)
        for i in range(m):
            p *= probs[i][z[i]]
            if not p:
                break
        tot += az * p
    tot -= a.get(tuple(y[1:]), Fr(0))
    tot += c * sum(probs[i][2] for i in range(m)) / m
    return tot


def interp_coeffs(vals, n):
    """vals[i][j] = f(i/n, j/n) for a polynomial f of degree <= n in each variable; return monomial coefficients."""
    # one-variable solve by Newton divided differences converted to monomials, applied along each axis
    xs = [Fr(i, n) for i in range(n + 1)]

    def solve1(v):
        # Lagrange: coefficients of sum_i v_i l_i(x)
        coef = [Fr(0)] * (n + 1)
        for i in range(n + 1):
            num = [Fr(1)]
            den = Fr(1)
            for j in range(n + 1):
                if j == i:
                    continue
                num = [Fr(0)] + num
                for k in range(len(num) - 1):
                    num[k] -= xs[j] * num[k + 1]
                den *= xs[i] - xs[j]
            for k in range(n + 1):
                coef[k] += v[i] * num[k] / den
        return coef
    rows = [solve1(vals[i]) for i in range(n + 1)]          # rows[i][l]: coefficient of t^l at s = i/n
    out = [[Fr(0)] * (n + 1) for _ in range(n + 1)]
    for l in range(n + 1):
        col = solve1([rows[i][l] for i in range(n + 1)])
        for k in range(n + 1):
            out[k][l] = col[k]
    return out


def bernstein_max(p, n):
    best = None
    for j in range(n + 1):
        for k in range(n + 1):
            b = sum(Fr(comb(j, i), comb(n, i)) * Fr(comb(k, l), comb(n, l)) * p[i][l]
                    for i in range(j + 1) for l in range(k + 1))
            best = b if best is None or b > best else best
    return best


def has_positive_cycle(nodes, edges):
    dist = {v: Fr(0) for v in nodes}
    for _ in range(len(nodes)):
        changed = False
        for (u, v, w) in edges:
            if dist[u] + w > dist[v]:
                dist[v] = dist[u] + w
                changed = True
        if not changed:
            return False
    for (u, v, w) in edges:
        if dist[u] + w > dist[v]:
            return True
    return False


def read_weights(path):
    a = {}
    for line in open(path):
        mt = re.match(r"\s*a\(([01?]+)\)\s*=\s*(-?\d+(?:/\d+)?)\s*$", line)
        if mt:
            a[tuple({"0": 0, "1": 1, "?": 2}[ch] for ch in mt.group(1))] = Fr(mt.group(2))
    return a


def check_box(e1, e2, d1, d2, m, c, C, a):
    for z in a:
        if len(z) != m or 2 not in z:
            return "bad weight word"
    words1 = list(itertools.product(range(3), repeat=m - 1))
    zs = list(itertools.product(range(3), repeat=m))
    A = lambda z: a.get(z, Fr(0))
    q1 = lambda z: Fr(1) if z[0] == 2 else Fr(0)
    if has_positive_cycle(words1, [(z[:-1], z[1:], q1(z) - A(z)) for z in zs]):
        return "(L) fails"
    if has_positive_cycle(words1, [(z[:-1], z[1:], A(z) - C * q1(z)) for z in zs]):
        return "(U) fails"
    n = m
    grid_e = [e1 + (e2 - e1) * Fr(i, n) for i in range(n + 1)]
    grid_d = [d1 + (d2 - d1) * Fr(j, n) for j in range(n + 1)]
    edges = []
    for y in itertools.product(range(3), repeat=m + 1):
        vals = [[phi_value(a, m, c, y, ee, dd) for dd in grid_d] for ee in grid_e]
        p = interp_coeffs(vals, n)
        edges.append((y[:m], y[1:], bernstein_max(p, n)))
    if has_positive_cycle(zs, edges):
        return "(D) fails"
    return "ok"


def main():
    e_lo, e_hi, d_lo, d_hi = (Fr(x) for x in sys.argv[1:5])
    boxes = []
    for lf in sys.argv[5:]:
        base = os.path.dirname(lf)
        for line in open(lf):
            t = line.split()
            if not t or t[0] != "VERIFIED":
                continue
            e1, e2, d1, d2 = (Fr(x) for x in t[1:5])
            kv = dict(zip(t[5::2], t[6::2]))
            boxes.append((e1, e2, d1, d2, int(kv["m"]), Fr(kv["c"]), Fr(kv["C"]), os.path.join(base, kv["file"])))
    # coverage: every cell of the grid of all box edges inside the rectangle lies in some box
    es = sorted({e_lo, e_hi} | {b[0] for b in boxes} | {b[1] for b in boxes})
    ds = sorted({d_lo, d_hi} | {b[2] for b in boxes} | {b[3] for b in boxes})
    es = [x for x in es if e_lo <= x <= e_hi]
    ds = [x for x in ds if d_lo <= x <= d_hi]
    uncovered = 0
    for i in range(len(es) - 1):
        em = (es[i] + es[i + 1]) / 2
        col = [b for b in boxes if b[0] <= em <= b[1]]
        for j in range(len(ds) - 1):
            dm = (ds[j] + ds[j + 1]) / 2
            if not any(b[2] <= dm <= b[3] for b in col):
                uncovered += 1
                if uncovered <= 5:
                    print("uncovered cell around eps %s d %s" % (float(em), float(dm)))
    print("boxes %d, grid cells %d, uncovered %d" % (len(boxes), (len(es) - 1) * (len(ds) - 1), uncovered))
    bad = 0
    worst = None
    for k, (e1, e2, d1, d2, m, c, C, f) in enumerate(boxes):
        res = check_box(e1, e2, d1, d2, m, c, C, read_weights(f))
        if res != "ok":
            bad += 1
            print("box", float(e1), float(e2), float(d1), float(d2), res)
        r = c / C
        worst = r if worst is None or r < worst else worst
        if (k + 1) % 25 == 0:
            print("%d boxes checked, %d bad" % (k + 1, bad), flush=True)
    print("checked %d boxes: %d bad; smallest rate c/C = %s = %.4g; uncovered cells %d; %s" %
          (len(boxes), bad, worst, float(worst), uncovered,
           "COVER VERIFIED" if bad == 0 and uncovered == 0 else "NOT VERIFIED"))


if __name__ == "__main__":
    main()
