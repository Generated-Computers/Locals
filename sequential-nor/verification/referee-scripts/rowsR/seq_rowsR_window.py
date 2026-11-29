# Referee checks for Subsection "More rows" (deterministic claims of Steps 2, 3a, 3b, 3c).
# Smoothed fixed-distance instances with small H; true rows 1..R, ideal rows 2..R,
# the rows "tilde" 3..R, built exactly as in the text.
# Usage: python3 -I seq_rowsR_window.py [seeds] [H] [K] [n] [R]
import random, sys

def NOR(a, b): return 1 if (a == 0 and b == 0) else 0
def f(v, o, b, w):
    if v == 0 and b == 1: return w
    if v == 1 and b == 1: return o & w
    if v == 0 and b == 0: return o | w
    return o
def read(pair, sym):
    return (NOR(pair[0], sym[0]), f(pair[0], pair[1], sym[0], sym[1]))

def depth(j, x):
    n = len(j) - 1
    D = [0] * (n + 1); D[1] = 1
    for i in range(2, n + 1):
        notg = (j[i] == i - 1); reset = (not notg) and x[j[i]] == 1; rel = (x[i - 1] == 0)
        if reset and rel: D[i] = 1 + D[j[i]]
        elif reset: D[i] = min(D[i - 1], 1 + D[j[i]])
        elif rel and not notg: D[i] = max(D[i - 1], 1 + D[j[i]])
        else: D[i] = D[i - 1]
    return D

def no_two_far(far, lo, hi):
    for i in range(lo + 2, hi + 1):
        if far.get(i - 1) and far.get(i): return False
    return True

def run(seed, H, K, n, eps, RR):
    R = random.Random(seed)
    pi = [0] * (n + 1); rho = [0] * (n + 1); j = [0] * (n + 1)
    for i in range(1, n + 1):
        pi[i] = 1 if R.random() < eps else 0
        rho[i] = R.randrange(i)
        j[i] = rho[i] if pi[i] else max(i - H, 0)
    x = [1] * (n + 1)
    for i in range(1, n + 1): x[i] = NOR(x[i - 1], x[j[i]])
    D = depth(j, x)
    cnt = {}
    def bump(k): cnt[k] = cnt.get(k, 0) + 1
    def fail(msg): raise AssertionError(msg)
    maxD = max(D)
    rows = range(1, RR + 1)
    for trial in range(30):
        a = R.randrange(RR * H + K + 2, n)
        J = min(H - K, n - a)
        t = R.randrange(0, max(1, maxD - RR + 1))
        I = lambda lev, p: 1 if D[p] > lev else 0
        g = lambda r, jj: a - (RR - r) * H + jj
        rng = range(-K + 1, J + 1)
        # geometry
        for r in range(2, RR + 1):
            if not (g(r - 1, J) <= g(r, -K)): fail("rows overlap")
        if g(0, J) > a - (RR - 1) * H - K: fail("g0 above s")
        psi_s = 0.4
        beta = {(r, jj): (1 if R.random() < psi_s else 0) for r in rows for jj in rng}
        tr = {r: {jj: (x[g(r, jj)], I(t + r, g(r, jj))) for jj in range(-K, J + 1)} for r in range(0, RR + 1)}
        near = {r: {jj: (pi[g(r, jj)] == 1 and rho[g(r, jj)] > g(1, jj)) for jj in rng} for r in rows}
        far = {r: {jj: (pi[g(r, jj)] == 1 and rho[g(r, jj)] <= g(1, jj) and x[rho[g(r, jj)]] == 1) for jj in rng} for r in rows}
        src = {r: {jj: (pi[g(r, jj)] == 1 and I(t + r - 1, rho[g(r, jj)]) == 1) for jj in rng} for r in rows}
        # source of an ideal/tilde row: resampled to rho <= g^1 that is open
        isrc = {r: {jj: (src[r][jj] and rho[g(r, jj)] <= g(1, jj)) for jj in rng} for r in rows}
        # row 1 against z
        for jj in rng:
            G = g(1, jj)
            sym = tr[0][jj] if pi[G] == 0 else (x[rho[G]], I(t, rho[G]))
            want = read(tr[1][jj - 1], sym)
            if want[0] != tr[1][jj][0] or tr[1][jj][1] > want[1]: fail("row1 bound")
            if want != tr[1][jj] and not src[1][jj]: fail("row1 equality off sources")
        def build(r, lower, start=(0, 0)):
            out = {-K: start}
            for jj in rng:
                G = g(r, jj)
                if pi[G] == 0: sym = lower[jj]
                elif rho[G] <= g(1, jj): sym = (x[rho[G]], I(t + r - 1, rho[G]))
                else: sym = (beta[(r, jj)], 0)
                out[jj] = read(out[jj - 1], sym)
            return out
        ide = {1: tr[1]}
        for r in range(2, RR + 1): ide[r] = build(r, ide[r - 1])
        til = {r: build(r, tr[r - 1]) for r in range(3, RR + 1)}
        # true pairs change as in the definition at steps that are not near
        for r in range(2, RR + 1):
            for jj in rng:
                if near[r][jj]: continue
                G = g(r, jj)
                sym = tr[r - 1][jj] if pi[G] == 0 else (x[rho[G]], I(t + r - 1, rho[G]))
                if read(tr[r][jj - 1], sym) != tr[r][jj]: fail("true row %d not as defined at a non-near step" % r)
        # start bound for Phi_0 (ideal rows start closed)
        srcstep = lambda i: 1 if (src[1][i] or any(isrc[r][i] for r in range(2, RR + 1))) else 0
        for i0 in range(-K + 1, 1):
            s0 = sum(tr[1][i][1] + srcstep(i) for i in range(-K + 1, i0 + 1))
            for r in range(2, RR + 1):
                if ide[r][i0][1] == 1 and s0 == 0: fail("ideal open at a column <= 0 without cause")
        s0 = sum(tr[1][i][1] + srcstep(i) for i in range(-K + 1, 1))
        if sum(ide[r][0][1] for r in range(2, RR + 1)) > (RR - 1) * s0: fail("Phi_0 bound")
        Delta = {r: {jj: (ide[r][jj] != tr[r][jj]) for jj in rng} for r in range(2, RR + 1)}
        def lastc(pred, i):
            c = i
            while c > -K and not pred(c): c -= 1
            return c
        for r in range(2, RR + 1):
            low_t = tr[r - 1]; low_i = ide[r - 1]
            for i in rng:
                cs = lastc(lambda c: near[r][c], i)
                Da = no_two_far(far[r], cs, i)
                # D^a also in the "there is c" form
                Da2 = any((c == -K or near[r][c]) and no_two_far(far[r], c, i) for c in range(-K, i + 1))
                if Da != Da2: fail("D^a: last near step is not the worst c")
                if r == 2:
                    if Delta[2][i] and not Da: fail("Delta^2 not in D^a")
                    if Delta[2][i]: bump("Delta2")
                else:
                    d1 = (tr[r][i] != til[r][i]); d2 = (til[r][i] != ide[r][i])
                    if d1 and not Da: fail("true/tilde differ outside D^a, row %d" % r)
                    cb = lastc(lambda c: Delta[r - 1][c], i)
                    Db = (cb > -K) and no_two_far(far[r], cb, i)
                    if d2:
                        bump("tilde/ideal differ r=%d" % r)
                        dist = [c for c in rng if c <= i and pi[g(r, c)] == 0 and Delta[r - 1][c]]
                        if not dist: fail("tilde/ideal differ without a disturbed step")
                        if not no_two_far(far[r], dist[-1], i): fail("tilde/ideal: two far ones after last disturbed")
                    if d2 and not Db: fail("tilde/ideal differ outside D^b, row %d" % r)
                    if Delta[r][i] and not (Da or Db): fail("Delta^r not in D^a u D^b")
                    if Delta[r][i]: bump("Delta%d" % r)
                    if Delta[r][i] and not Da: bump("Delta%d only via D^b" % r)
            # status bounds used for A and B: for every c <= l
            for name, row, low, sr in (("true", tr[r], low_t, src[r]), ("ideal", ide[r], low_i, isrc[r])) + ((("tilde", til[r], low_t, isrc[r]),) if r >= 3 else ()):
                acc = {}
                for l in rng:
                    tot = 0
                    for c in range(l, -K, -1):
                        tot += low[c][1] + (1 if sr[c] else 0)
                        if row[l][1] > row[c - 1][1] + tot: fail("status bound %s row %d" % (name, r))
                # alive bound (after eq. rows3alive), with a start that may be open
                for l in rng:
                    if row[l][1] != 1: continue
                    ls = [e for e in rng if e <= l and ((pi[g(r, e)] == 0 and low[e][1] == 1) or sr[e])]
                    lp = ls[-1] if ls else -K
                    if not ls and row[-K][1] != 1: fail("alive: open without cause, %s row %d" % (name, r))
                    if any(far[r][e] and not sr[e] for e in range(lp + 1, l + 1)): fail("alive: far one after last open read, %s row %d" % (name, r))
                    if any(far[r][e] for e in range(lp + 1, l + 1)): fail("alive(strict): far one after last open read, %s row %d" % (name, r))
                    bump("alive tested")
        # Step 3c second use: the split for the top row
        r = RR
        for jj in rng:
            cs = lastc(lambda c: near[r][c], jj)
            if til[r][jj] != tr[r][jj]:
                base = tr[r][cs - 1][1] if cs > -K else tr[r][-K][1]
                if tr[r][jj][1] > base + sum(tr[r - 1][e][1] + src[r][e] for e in range(max(cs, 1 - K), jj + 1)): fail("(B) split")
            if tr[r][jj][1] > til[r][jj][1] + (1 if til[r][jj] != tr[r][jj] else 0): fail("(B) final")
            for rr in range(2, RR):
                if ide[rr][jj][1] > tr[rr][jj][1] + (1 if Delta[rr][jj] else 0): fail("rowsRV")
    return cnt

if __name__ == "__main__":
    seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    H = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    K = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    n = int(sys.argv[4]) if len(sys.argv) > 4 else 1600
    RR = int(sys.argv[5]) if len(sys.argv) > 5 else 4
    tot = {}
    for eps in (0.1, 0.2, 0.3, 0.45):
        for sd in range(seeds):
            c = run(1000 * sd + int(eps * 1000), H, K, n, eps, RR)
            for k, v in c.items(): tot[k] = tot.get(k, 0) + v
    print("R=%d H=%d K=%d n=%d: all assertions passed; counts:" % (RR, H, K, n), sorted(tot.items()))
