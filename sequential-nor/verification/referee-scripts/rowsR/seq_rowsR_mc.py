# Referee Monte Carlo for Steps 3a/3b of Subsection "More rows": the entrywise bounds
# (eq:rowsRa), (eq:rowsR2), (eq:rowsRb) with empirical U, V, S, x0.
# One window of R rows of a smoothed fixed-distance instance; the factor is m = 1[O_s >= p0 (s+1)]
# (F_s-measurable), on which every far step has conditional probability >= pf = eps*O_s/(a+J)
# >= eps*p0*(s+1)/(a+J); kappa = sqrt(1-pf^2), r1 = 1-pf; R eps/m_0 is replaced by the true
# bound PN on the probability of a near step.  The derivation of A and B holds verbatim with
# these numbers, so LHS <= RHS must hold up to sampling error.
# Usage: python3 -I seq_rowsR_mc.py [samples] [eps] [H] [K] [R] [t] [aH]
import random, sys, math

def NOR(a, b): return 1 if (a == 0 and b == 0) else 0
def f(v, o, b, w):
    if v == 0 and b == 1: return w
    if v == 1 and b == 1: return o & w
    if v == 0 and b == 0: return o | w
    return o
def read(pair, sym): return (NOR(pair[0], sym[0]), f(pair[0], pair[1], sym[0], sym[1]))

def main():
    NS = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    eps = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
    H = int(sys.argv[3]) if len(sys.argv) > 3 else 24
    K = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    RR = int(sys.argv[5]) if len(sys.argv) > 5 else 4
    t = int(sys.argv[6]) if len(sys.argv) > 6 else 2
    aH = int(sys.argv[7]) if len(sys.argv) > 7 else 16
    xfix = int(sys.argv[8]) if len(sys.argv) > 8 else 0
    a = aH * H; J = H - K; n = a + J; s = a - (RR - 1) * H - K
    p0 = 0.36
    pf = eps * p0 * (s + 1) / (a + J)
    kap = math.sqrt(1 - pf * pf); r1 = 1 - pf
    PN = eps * (RR - 1) * H / (a - (RR - 1) * H - K)
    cols = list(range(-K + 1, J + 1)); M = len(cols)
    g = lambda r, jj: a - (RR - r) * H + jj
    rnd = random.Random(12345)
    Z = lambda: {e: 0.0 for e in range(-K, J + 1)}
    U = {r: Z() for r in range(1, RR + 1)}; V = {r: Z() for r in range(1, RR + 1)}; S = {r: Z() for r in range(1, RR + 1)}
    Q = {r: {} for r in range(2, RR + 1)}; Qh = {r: {} for r in range(2, RR + 1)}
    DA = {r: {} for r in range(2, RR + 1)}; DAh = {r: {} for r in range(2, RR + 1)}
    nm = 0
    for it in range(NS):
        pi = [0] * (n + 1); rho = [0] * (n + 1); x = [1] * (n + 1); D = [0] * (n + 1)
        for i in range(1, n + 1):
            if rnd.random() < eps: pi[i] = 1; p = rnd.randrange(i)
            else: p = i - H if i > H else 0
            rho[i] = p
            xi = NOR(x[i - 1], x[p]); x[i] = xi
            if i == 1: D[1] = 1; continue
            notg = (p == i - 1); reset = (not notg) and x[p] == 1; rel = (x[i - 1] == 0)
            if reset and rel: D[i] = 1 + D[p]
            elif reset: D[i] = min(D[i - 1], 1 + D[p])
            elif rel and not notg: D[i] = max(D[i - 1], 1 + D[p])
            else: D[i] = D[i - 1]
        Os = sum(x[:s + 1])
        if Os < p0 * (s + 1): continue
        nm += 1
        psi = Os / (s + 1)
        I = lambda lev, p: 1 if D[p] > lev else 0
        tr = {r: {jj: (x[g(r, jj)], I(t + r, g(r, jj))) for jj in range(-K, J + 1)} for r in range(1, RR + 1)}
        near = {}; far = {}; src = {}
        for r in range(2, RR + 1):
            for jj in cols:
                G = g(r, jj)
                near[(r, jj)] = pi[G] == 1 and rho[G] > g(1, jj)
                far[(r, jj)] = pi[G] == 1 and rho[G] <= g(1, jj) and x[rho[G]] == 1
                src[(r, jj)] = pi[G] == 1 and D[rho[G]] > t + r - 1
        def build(r, lower):
            out = {-K: (0, 0)}
            for jj in cols:
                G = g(r, jj)
                if pi[G] == 0: sym = lower[jj]
                elif rho[G] <= g(1, jj): sym = (x[rho[G]], I(t + r - 1, rho[G]))
                else: sym = (1 if rnd.random() < psi else 0, 0)
                out[jj] = read(out[jj - 1], sym)
            return out
        ide = {1: tr[1]}
        for r in range(2, RR + 1): ide[r] = build(r, ide[r - 1])
        for r in range(1, RR + 1):
            for e in range(-K, J + 1):
                if tr[r][e][1]: U[r][e] += 1
                if ide[r][e][1]: V[r][e] += 1
            if r >= 2:
                for e in cols:
                    if src[(r, e)]: S[r][e] += 1
        for r in range(2, RR + 1):
            # D^a: last near step, no two consecutive far ones after it
            da = []; dl = []
            cs = -K; run2 = False   # run2: two consecutive far ones seen in (cs, i]
            prevfar = False
            for i in cols:
                if near[(r, i)]: cs = i; run2 = False; prevfar = False
                else:
                    fr = far[(r, i)]
                    if fr and prevfar: run2 = True
                    prevfar = fr
                if not run2: da.append(i)
                if ide[r][i] != tr[r][i]: dl.append(i)
            ot = [l for l in cols if tr[r][l][1]]; oi = [l for l in cols if ide[r][l][1]]
            for i in dl:
                for l in ot: Q[r][(i, l)] = Q[r].get((i, l), 0) + 1
                for l in oi: Qh[r][(i, l)] = Qh[r].get((i, l), 0) + 1
            for i in da:
                for l in ot: DA[r][(i, l)] = DA[r].get((i, l), 0) + 1
                for l in oi: DAh[r][(i, l)] = DAh[r].get((i, l), 0) + 1
    N = float(NS)
    for r in U:
        for e in U[r]: U[r][e] /= N; V[r][e] /= N; S[r][e] /= N
    def opA(X, Y, Sx, x0, xk):
        out = {}
        for i in cols:
            for l in cols:
                v = 0.0
                for c in range(-K + 1, i + 1):
                    mm = min(c - 1, l)
                    v += PN * kap ** (i - c - 1) * ((xk if mm == -K else X[mm]) + sum(Y[e] for e in range(c, l + 1)))
                v += kap ** (i + K - 1) * (x0 + sum(Y[e] for e in range(-K + 1, l + 1)))
                v += sum(kap ** max(i - e - 1, 0) * Sx[e] for e in range(-K + 1, l + 1))
                out[(i, l)] = v
        return out
    def opB(Qa, Sx, x0):
        out = {}
        for i in cols:
            for l in cols:
                v = 0.0
                for c in range(-K + 1, i + 1):
                    lam = min(c - 1, l)
                    w = r1 ** (lam + K) * x0
                    w += sum(r1 ** (lam - lp) * (Qa[(c, lp)] + Sx[lp]) for lp in range(-K + 1, lam + 1))
                    w += sum(Qa[(c, e)] for e in range(c, l + 1))
                    v += kap ** (i - c - 1) * w
                v += sum(kap ** max(i - e - 1, 0) * Sx[e] for e in range(-K + 1, l + 1))
                out[(i, l)] = v
        return out
    print("samples %d, with m=1: %d; eps=%.2f H=%d K=%d R=%d t=%d a=%d  pf=%.4f kappa=%.4f r1=%.4f PN=%.4f  X_{-K}=%s"
          % (NS, nm, eps, H, K, RR, t, a, pf, kap, r1, PN, "x0" if xfix else "0"))
    for r in range(1, RR + 1):
        print(" row %d: sum_e U = %.3f, sum_e V = %.3f, sum_e S = %.4f, x0 = %.4f" % (r, sum(U[r][e] for e in cols), sum(V[r][e] for e in cols), sum(S[r][e] for e in cols), U[r][-K]))
    def cmp(name, emp, bound):
        worst = 0.0; nviol = 0; minratio = 1e9; tot_e = 0.0; tot_b = 0.0
        for key in bound:
            pe = emp.get(key, 0) / N; se = math.sqrt(max(pe * (1 - pe), 1.0 / N) / N)
            zsc = (pe - bound[key]) / se
            if zsc > worst: worst = zsc
            if zsc > 3: nviol += 1
            if pe > 0: minratio = min(minratio, bound[key] / pe)
            tot_e += pe; tot_b += bound[key]
        print(" %-34s entries %d  sum LHS %.4f  sum RHS %.4f  min RHS/LHS %.3f  worst z %.2f  entries with z>3: %d"
              % (name, len(bound), tot_e, tot_b, minratio, worst, nviol))
    Qe = lambda d: {k: d.get(k, 0) / N for k in [(i, l) for i in cols for l in cols]}
    for r in range(2, RR + 1):
        x0 = U[r][-K]
        A1 = opA(U[r], U[r - 1], S[r], x0, x0 if xfix else 0.0)
        A2 = opA(V[r], V[r - 1], S[r], 0.0, 0.0)
        cmp("rowsRa true, r=%d" % r, DA[r], A1)
        cmp("rowsRa ideal, r=%d" % r, DAh[r], A2)
        if r == 2:
            cmp("rowsR2 Q_2", Q[2], A1); cmp("rowsR2 hatQ_2", Qh[2], A2)
        else:
            # (eq:rowsRb) with the EMPIRICAL Q_{r-1} (tests the one step r-1 -> r)
            B1 = opB(Qe(Q[r - 1]), S[r], x0); B2 = opB(Qe(Qh[r - 1]), S[r], 0.0)
            cmp("rowsRb Q_%d" % r, Q[r], {k: A1[k] + B1[k] for k in A1})
            cmp("rowsRb hatQ_%d" % r, Qh[r], {k: A2[k] + B2[k] for k in A2})
            # B alone must bound the part of Delta outside D^a ... (not separated here)
main()
