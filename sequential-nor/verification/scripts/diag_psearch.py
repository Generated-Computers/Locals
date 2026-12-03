"""diag_psearch.py: the search for the cover of Lemma 177(ii): adaptive cover of a (noise, density) rectangle by boxes with bilinear weight certificates.

For a box: solve the LP (diag_ipmp, floating point, a search only) with weights and potentials bilinear in the box
parameters; take c = frac * c*; write the certificate (weights rounded up, potentials rounded, denominator DEN,
C+1 in place of the C of the LP) and check it exactly with diag_pcheck.  If the check fails, the same weights,
re-parametrized, are tried on the quarters of the box (down to REUSE levels); only the parts that still fail get a
new LP.  Boxes are split into quarters.  The search is not
part of the proof: every certificate is checked by diag_pcheck, and diag_pcheck -r checks the cover.
Runs used (NP = points per side of the grid of the linear program; OUT = output folder):
  NP=5 python3 diag_psearch.py 5,6 2/125 1/50 83/250 251/500 2 2 OUT 1/10          (noise_0016_002)
  NP=4 python3 diag_psearch.py 6 1/100 2/125 83/250 251/500 3 2 OUT 1/10            (noise_001_0016)
  NP=4 python3 diag_psearch.py 6 9/1000 1/100 83/250 251/500 1 2 OUT 1/10           (noise_0009_001, c_*)
  NP=4 python3 diag_psearch.py 6 9/1000 1/100 83/250 417/1000 2 2 OUT 1/10 1/20000  (noise_0009_001, d_*)
  NP=4 python3 diag_psearch.py 6 17/2000 9/1000 83/250 251/500 1 2 OUT 1/10 1/20000 (noise_0085_009)
  NP=4 python3 diag_psearch.py 6 1/125 17/2000 83/250 251/500 1 2 OUT 1/10 1/20000  (noise_008_0085)
The first three runs used an earlier version that halved boxes (along eps while the relative eps-width exceeded
2/25, else along d) with IPMTAU=1e-8; the third was stopped when its halving along d failed below the minimum
width, and the fourth, with this version, covered what it had left; the last two also used this version.
usage: python3 diag_psearch.py MS e_lo e_hi d_lo d_hi ne nd outdir [frac] [minwidth]
"""
import sys, os, re, subprocess, time, math
from fractions import Fraction as Fr

HERE = os.path.dirname(os.path.abspath(__file__))
C = 20
B = 200
DEN = 10 ** 10
NP = os.environ.get("NP", "5")
REUSE = int(os.environ.get("REUSE", "3"))
os.environ.setdefault("IPMTAU", "1e-7")
counter = [0]


def fr_str(x):
    x = Fr(x)
    return "%d/%d" % (x.numerator, x.denominator)


def halves(box):
    """the four quarters of a box (the name is kept from an earlier version that halved boxes)."""
    e1, e2, d1, d2 = box
    em, dm = (e1 + e2) / 2, (d1 + d2) / 2
    return [(e1, em, d1, dm), (e1, em, dm, d2), (em, e2, d1, dm), (em, e2, dm, d2)]


def solve(m, box):
    args = [os.path.join(HERE, "diag_ipmp"), str(m), str(B), str(C)] + ["%.17g" % float(x) for x in box] + ["1", "1", NP]
    out = subprocess.run(args, capture_output=True, text=True).stdout.splitlines()
    if not out:
        return None, None
    mt = re.match(r"cstar (\S+) status", out[0])
    cstar = float(mt.group(1)) if mt else float("nan")
    W = {}
    for ln in out[1:]:
        t = ln.split()
        if len(t) == 4 and t[0] in ("A", "H"):
            W[(t[0], t[1], t[2])] = float(t[3])
    return cstar, W


def restrict(W, parent, child):
    """weights bilinear in the parent's (u,v), re-parametrized to the child's (u',v')."""
    pe1, pe2, pd1, pd2 = parent
    ce1, ce2, cd1, cd2 = child
    ua, ub = float((ce1 - pe1) / (pe2 - pe1)), float((ce2 - pe1) / (pe2 - pe1))
    va, vb = float((cd1 - pd1) / (pd2 - pd1)), float((cd2 - pd1) / (pd2 - pd1))
    du, dv = ub - ua, vb - va
    words = {(k[0], k[2]) for k in W}
    out = {}
    for (t, w) in words:
        a00, a01, a10, a11 = (W.get((t, ij, w), 0.0) for ij in ("00", "01", "10", "11"))
        out[(t, "00", w)] = a00 + a01 * va + a10 * ua + a11 * ua * va
        out[(t, "01", w)] = (a01 + a11 * ua) * dv
        out[(t, "10", w)] = (a10 + a11 * va) * du
        out[(t, "11", w)] = a11 * du * dv
    return out


def write_and_check(m, box, c, W, path):
    lines = ["box %s %s %s %s" % tuple(fr_str(x) for x in box), "param %d %d %s %d" % (m, C + 1, fr_str(c), DEN)]
    for (t, ij, w), val in sorted(W.items()):
        v = val * DEN
        lines.append("%s %s %s %d" % (t, ij, w, math.ceil(v) if t == "A" else round(v)))
    open(path, "w").write("\n".join(lines) + "\n")
    chk = subprocess.run([os.path.join(HERE, "diag_pcheck"), path], capture_output=True, text=True).stdout
    return chk.startswith("OK")


def try_box(m, box, frac, outdir, log):
    """LP on box; check it and, by re-use, its parts.  Returns the list of parts that are still uncovered."""
    cstar, W = solve(m, box)
    if cstar is None or not cstar > 0:
        return [box], cstar
    c = Fr(int(frac * Fr(cstar) * 10 ** 12), 10 ** 12)
    pending = [(box, 0)]
    left = []
    while pending:
        b, lev = pending.pop()
        counter[0] += 1
        tag = "b%05d" % counter[0]
        path = os.path.join(outdir, tag + ".txt")
        Wb = W if b == box else restrict(W, box, b)
        if write_and_check(m, b, c, Wb, path):
            log.write("VERIFIED %s %s %s %s m %d file %s cstar %.4g level %d\n" % (b + (m, tag + ".txt", cstar, lev)))
            log.flush()
        else:
            os.remove(path)
            if lev < REUSE:
                pending += [(h, lev + 1) for h in halves(b)]
            else:
                left.append(b)
    return left, cstar


def main():
    ms = [int(x) for x in sys.argv[1].split(",")]
    e_lo, e_hi, d_lo, d_hi = (Fr(x) for x in sys.argv[2:6])
    ne, nd = int(sys.argv[6]), int(sys.argv[7])
    outdir = sys.argv[8]
    frac = Fr(sys.argv[9]) if len(sys.argv) > 9 else Fr(1, 10)
    minw = Fr(sys.argv[10]) if len(sys.argv) > 10 else Fr(1, 100000)
    os.makedirs(outdir, exist_ok=True)
    log = open(os.path.join(outdir, "cover.log"), "a")
    queue = []
    for i in range(ne):
        for j in range(nd):
            queue.append((e_lo + (e_hi - e_lo) * i / ne, e_lo + (e_hi - e_lo) * (i + 1) / ne,
                          d_lo + (d_hi - d_lo) * j / nd, d_lo + (d_hi - d_lo) * (j + 1) / nd))
    t0 = time.time()
    nlp = 0
    while queue:
        box = queue.pop()
        info = []
        rest = [box]
        for m in ms:
            nlp += 1
            rest, cstar = try_box(m, box, frac, outdir, log)
            info.append("m%d:%s:%d" % (m, "nan" if cstar is None else "%.3g" % cstar, len(rest)))
            if not rest:
                break
        for b in rest:
            if min(b[1] - b[0], b[3] - b[2]) < minw:
                log.write("FAILED %s %s %s %s\n" % b)
            else:
                queue += halves(b)
        log.flush()
        print("%d LPs, %d queued, %.0f s: %s" % (nlp, len(queue), time.time() - t0, " ".join(info)), flush=True)
    print("done: %d LPs, %.0f s" % (nlp, time.time() - t0), flush=True)


main()
