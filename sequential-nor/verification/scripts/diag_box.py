"""diag_box.py: exact check of one weight function on a whole box of (noise, density); used by the search
diag_search.py.  The independent check of the cover is diag_check.py.

PCA on {0,1,?}: z_i = R(y_{i-1}, y_i), R(L,B) = NOR_K(L,B) w.p. 1-eps, 0 w.p. eps*d, NOT_K(L) w.p. eps*(1-d).
A site's rule is the mixture theta = (1-eps, eps*d, eps*(1-d)) of the three kernels.  For (eps,d) in
[e1,e2] x [d1,d2] the vector (eps*d, eps*(1-d)) lies in the quadrilateral with the four corner images as
vertices (eps1 <= u+v <= eps2, d1 <= u/(u+v) <= d2).  For fixed weights, the (D) weight of an edge y,
  phi_y = sum_z a(z) prod_i P(z_i | y_{i-1}, y_i; theta_i) - a(y_1..y_m) + (c/m) sum_i P(z_i = ? | ...; theta_i),
is affine in each theta_i separately, so its maximum over theta_1..theta_m in the quadrilateral is its maximum
over the corners, chosen independently at each site.  That maximum bounds phi_y on the box.  If the
maximum mean cycle of these bounds is <= 0, then for every (eps,d) in the box and every shift-invariant mu,
  w(F mu) + c (F mu)(?) <= w(mu)            (averaged c-term: (F mu)(?) = (1/m) sum_i (F mu)(z_i = ?)).
(L) mu(?) <= w(mu) and (U) w(mu) <= C mu(?) do not depend on (eps,d); they are checked by Karp's maximum mean cycle.
The default bound for (D) is box_D_bern: phi_y is a polynomial of degree <= m in eps and in d, bounded on the box by
its largest Bernstein coefficient.  With CORNER=1 in the environment the corner bound above is used instead (it
loses to first order in the size of the box).
usage: python3 -I diag_box.py e1 e2 d1 d2 c C weightfile [more boxes as e1 e2 d1 d2 ...]
"""
import sys, re, itertools
from fractions import Fraction as Fr


def kernel(L, B, th):
    al, be, ga = th
    pr = [Fr(0)] * 3
    nor = 0 if (L == 1 or B == 1) else (1 if (L == 0 and B == 0) else 2)
    nt = 2 if L == 2 else 1 - L
    pr[nor] += al
    pr[0] += be
    pr[nt] += ga
    return pr


def karp_max_mean(n, edges):
    """nodes 0..n-1, edges (u, v, w); maximum mean weight of a cycle (exact)."""
    D = [[None] * n for _ in range(n + 1)]
    for i in range(n):
        D[0][i] = Fr(0)
    for k in range(1, n + 1):
        Dk, Dp = D[k], D[k - 1]
        for (u, v, w) in edges:
            a = Dp[u]
            if a is None:
                continue
            val = a + w
            if Dk[v] is None or val > Dk[v]:
                Dk[v] = val
    best = None
    for v in range(n):
        if D[n][v] is None:
            continue
        worst = None
        for k in range(n):
            if D[k][v] is None:
                continue
            q = (D[n][v] - D[k][v]) / (n - k)
            if worst is None or q < worst:
                worst = q
        if worst is not None and (best is None or worst > best):
            best = worst
    return best


def read_weights(path):
    a = {}
    for line in open(path):
        mt = re.search(r"a\(([01?]+)\)\s*=\s*(-?[0-9./eE+-]+)", line)
        if mt:
            a[tuple("01?".index(ch) for ch in mt.group(1))] = Fr(mt.group(2))
    return a


def code(word):
    v = 0
    for x in word:
        v = 3 * v + x
    return v


def check_LU(a, m, C):
    A = lambda z: a.get(z, Fr(0))
    for z in itertools.product(range(3), repeat=m):
        if 2 not in z and A(z) != 0:
            raise SystemExit("weight on a word without ?")
    n1 = 3 ** (m - 1)
    zs = list(itertools.product(range(3), repeat=m))
    lamL = -karp_max_mean(n1, [(code(z[:-1]), code(z[1:]), -(A(z) - (1 if z[0] == 2 else 0))) for z in zs])
    lamU = karp_max_mean(n1, [(code(z[:-1]), code(z[1:]), A(z) - C * (1 if z[0] == 2 else 0)) for z in zs])
    return lamL, lamU


def box_D(a, m, c, e1, e2, d1, d2):
    """maximum mean cycle of the per-edge corner maxima of phi_y over the box."""
    A = lambda z: a.get(z, Fr(0))
    verts = [(1 - e, e * d, e * (1 - d)) for e in (e1, e2) for d in (d1, d2)]
    V = len(verts)
    # tensor of a over z, as dict prefix-tuple -> list indexed by later choices
    edges = []
    cm = c / m
    for y in itertools.product(range(3), repeat=m + 1):
        K = [[kernel(y[i - 1], y[i], th) for th in verts] for i in range(1, m + 1)]  # K[i][v][out]
        # contract from the last site: T maps (z_1..z_k) -> list over (v_{k+1}..v_m) flattened
        T = {}
        for z in itertools.product(range(3), repeat=m):
            T[z] = [A(z)]
        for k in range(m, 0, -1):
            Kk = K[k - 1]
            NT = {}
            for pre in itertools.product(range(3), repeat=k - 1):
                out = []
                for v in range(V):
                    kv = Kk[v]
                    t0, t1, t2 = T[pre + (0,)], T[pre + (1,)], T[pre + (2,)]
                    for j in range(len(t0)):
                        s = Fr(0)
                        if kv[0]:
                            s += kv[0] * t0[j]
                        if kv[1]:
                            s += kv[1] * t1[j]
                        if kv[2]:
                            s += kv[2] * t2[j]
                        out.append(s)
                NT[pre] = out
            T = NT
        vals = T[()]  # index = v_1 * V^{m-1} + ... (v_1 outermost)
        # c-term, separable: max over all corner choices of sum (value + c-term) -- do it jointly
        best = None
        for idx, combo in enumerate(itertools.product(range(V), repeat=m)):
            s = vals[idx] + cm * sum(K[i][combo[i]][2] for i in range(m))
            if best is None or s > best:
                best = s
        phi = best - A(y[1:])
        edges.append((code(y[:m]), code(y[1:]), phi))
    return karp_max_mean(3 ** m, edges)


def comb(n, k):
    from math import comb as cb
    return cb(n, k)


def pmul(p, q, n):
    """product of polynomials in (s,t) stored as (n+1)x(n+1) lists; degree in each variable stays <= n here."""
    r = [[Fr(0)] * (n + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        for j in range(n + 1):
            if p[i][j]:
                for k in range(n + 1 - i):
                    for l in range(n + 1 - j):
                        if q[k][l]:
                            r[i + k][j + l] += p[i][j] * q[k][l]
    return r


def padd(p, q, n, f=Fr(1)):
    return [[p[i][j] + f * q[i][j] for j in range(n + 1)] for i in range(n + 1)]


def box_D_bern(a, m, c, e1, e2, d1, d2):
    """exact: for each edge, phi_y(eps,d) is a polynomial of degree <= m in eps and in d; bound its maximum on the
    box by its largest Bernstein coefficient of degree (m,m); then the maximum mean cycle of the bounds."""
    A = lambda z: a.get(z, Fr(0))
    n = m
    Z = lambda: [[Fr(0)] * (n + 1) for _ in range(n + 1)]
    de, dd = e2 - e1, d2 - d1
    # eps = e1 + de*s, d = d1 + dd*t
    E = Z(); E[0][0] = e1; E[1][0] = de
    Dp = Z(); Dp[0][0] = d1; Dp[0][1] = dd
    one = Z(); one[0][0] = Fr(1)
    al = padd(one, E, n, Fr(-1))
    be = pmul(E, Dp, n)
    ga = padd(E, be, n, Fr(-1))
    zero = Z()

    def kern(L, B):
        pr = [Z(), Z(), Z()]
        nor = 0 if (L == 1 or B == 1) else (1 if (L == 0 and B == 0) else 2)
        nt = 2 if L == 2 else 1 - L
        pr[nor] = padd(pr[nor], al, n)
        pr[0] = padd(pr[0], be, n)
        pr[nt] = padd(pr[nt], ga, n)
        return pr
    KK = {(L, B): kern(L, B) for L in range(3) for B in range(3)}
    W = [[Fr(comb(j, i), comb(n, i)) for i in range(n + 1)] for j in range(n + 1)]
    edges = []
    for y in itertools.product(range(3), repeat=m + 1):
        K = [KK[(y[i - 1], y[i])] for i in range(1, m + 1)]
        T = {z: A(z) for z in itertools.product(range(3), repeat=m)}
        T = {z: (None if v == 0 else v) for z, v in T.items()}
        # T values: scalar weight at start; contract last site first
        cur = {}
        for z, v in T.items():
            if v is None:
                continue
            cur[z] = [[v if (i == 0 and j == 0) else Fr(0) for j in range(n + 1)] for i in range(n + 1)]
        for k in range(m, 0, -1):
            Kk = K[k - 1]
            nxt = {}
            for z, p in cur.items():
                pre = z[:k - 1]
                q = pmul(Kk[z[k - 1]], p, n)
                nxt[pre] = padd(nxt[pre], q, n) if pre in nxt else q
            cur = nxt
        g = cur.get((), Z())
        for i in range(m):
            g = padd(g, K[i][2], n, c / m)
        g[0][0] -= A(y[1:])
        best = None
        for j in range(n + 1):
            for k in range(n + 1):
                b = Fr(0)
                for i in range(j + 1):
                    if W[j][i] == 0:
                        continue
                    for l in range(k + 1):
                        if g[i][l]:
                            b += W[j][i] * W[k][l] * g[i][l]
                if best is None or b > best:
                    best = b
        edges.append((code(y[:m]), code(y[1:]), best))
    return karp_max_mean(3 ** m, edges)


def main():
    args = sys.argv[1:]
    e1, e2, d1, d2, c, C = (Fr(x) for x in args[:6])
    a = read_weights(args[6])
    m = len(next(iter(a)))
    lamL, lamU = check_LU(a, m, C)
    print("m", m, "c", c, "C", C, " (L) min mean", float(lamL), " (U) max mean", float(lamU),
          "OK" if lamL >= 0 and lamU <= 0 else "FAIL")
    boxes = [tuple(Fr(x) for x in args[0:4])] + [tuple(Fr(x) for x in args[7 + 4 * k:11 + 4 * k])
                                                 for k in range((len(args) - 7) // 4)]
    for (e1, e2, d1, d2) in boxes:
        import os
        lam = box_D(a, m, c, e1, e2, d1, d2) if os.environ.get('CORNER') else box_D_bern(a, m, c, e1, e2, d1, d2)
        print("box eps [%s, %s] d [%s, %s]: max mean (D) %.3e %s" % (e1, e2, d1, d2, float(lam),
              "VERIFIED" if lam <= 0 else "fails"))


if __name__ == "__main__":
    main()
