"""diag_search.py: adaptive cover of a (noise, density) rectangle by boxes with exactly verified weight functions.

For a box and for each window m in MS (in order): solve the LP in floating point (diag_ipm, compiled from diag_ipm.c) with (D) at the four
corners and the centre, take c = frac * c* (rounded down to 9 decimals) and the weights rounded up to 6 decimals, and
check the box exactly (diag_box.py: (L), (U) with C+1, and (D) on the whole box by Bernstein coefficients).
The first m that passes is logged; if none passes, the box is split in four.  The search is not part of the proof;
diag_check.py checks the log independently.
The cover of the paper: (cc -O2 -o diag_ipm diag_ipm.c -lm)
  python3 -I diag_search.py 3,4 1/10 11/50 41/125 101/200 6 3 diag_cover/noise_010_022
  python3 -I diag_search.py 3,4 1/20 1/10 41/125 101/200 5 6 diag_cover/noise_005_010
  python3 -I diag_search.py 4,5 1/50 1/20 41/125 101/200 6 6 diag_cover/noise_002_005
usage: python3 -I diag_search.py MS e_lo e_hi d_lo d_hi ne nd outdir [frac] [minwidth]     (MS like 3,4)
"""
import sys, os, re, subprocess, time
from fractions import Fraction as Fr
from math import ceil, floor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import diag_box as bv

HERE = os.path.dirname(os.path.abspath(__file__))
C = 20
B = 200


def solve(m, pts):
    args = [os.path.join(HERE, "diag_ipm"), str(m), str(B), str(C)]
    for (e, d) in pts:
        args += ["%.17g" % float(e), "%.17g" % float(d)]
    out = subprocess.run(args, capture_output=True, text=True).stdout
    mt = re.match(r"cstar (\S+) status (\S+) maxviol (\S+)", out)
    if not mt or mt.group(1) in ("nan", "-nan"):
        return None, None
    a = {}
    for line in out.splitlines()[1:]:
        t = re.match(r"\s*a\(([01?]+)\) = (\S+)", line)
        if t:
            a[tuple("01?".index(ch) for ch in t.group(1))] = Fr(ceil(Fr(t.group(2)) * 10 ** 6), 10 ** 6)
    return float(mt.group(1)), a


def main():
    MS = [int(x) for x in sys.argv[1].split(",")]
    e_lo, e_hi, d_lo, d_hi = (Fr(x) for x in sys.argv[2:6])
    ne, nd = int(sys.argv[6]), int(sys.argv[7])
    outdir = sys.argv[8]
    frac = float(Fr(sys.argv[9])) if len(sys.argv) > 9 else 0.6
    minw = Fr(sys.argv[10]) if len(sys.argv) > 10 else Fr(1, 20000)
    os.makedirs(outdir, exist_ok=True)
    log = open(os.path.join(outdir, "cover.log"), "a")
    queue = []
    for i in range(ne):
        for j in range(nd):
            queue.append((e_lo + (e_hi - e_lo) * i / ne, e_lo + (e_hi - e_lo) * (i + 1) / ne,
                          d_lo + (d_hi - d_lo) * j / nd, d_lo + (d_hi - d_lo) * (j + 1) / nd))
    nbox = 0
    t0 = time.time()
    while queue:
        e1, e2, d1, d2 = queue.pop()
        nbox += 1
        tag = "b%05d" % nbox
        pts = [(e1, d1), (e1, d2), (e2, d1), (e2, d2), ((e1 + e2) / 2, (d1 + d2) / 2)]
        done = False
        for m in MS:
            cstar, a = solve(m, pts)
            if cstar is None or cstar <= 0:
                continue
            c = Fr(floor(frac * cstar * 10 ** 9), 10 ** 9)
            if c <= 0:
                continue
            lamL, lamU = bv.check_LU(a, m, C + 1)
            if not (lamL >= 0 and lamU <= 0):
                continue
            if bv.box_D_bern(a, m, c, e1, e2, d1, d2) > 0:
                continue
            with open(os.path.join(outdir, tag + ".txt"), "w") as g:
                for z in sorted(a):
                    g.write("a(%s) = %s\n" % ("".join("01?"[x] for x in z), a[z]))
            log.write("VERIFIED %s %s %s %s m %d c %s C %d file %s rate %.4g\n" % (e1, e2, d1, d2, m, c, C + 1, tag + ".txt", float(c / (C + 1))))
            done = True
            break
        if not done:
            if min(e2 - e1, d2 - d1) / 2 < minw:
                log.write("FAILED %s %s %s %s\n" % (e1, e2, d1, d2))
            else:
                em, dm = (e1 + e2) / 2, (d1 + d2) / 2
                queue += [(e1, em, d1, dm), (e1, em, dm, d2), (em, e2, d1, dm), (em, e2, dm, d2)]
        log.flush()
        if nbox % 20 == 0:
            print("%d boxes tried, %d queued, %.0f s" % (nbox, len(queue), time.time() - t0), flush=True)
    print("done: %d boxes tried, %.0f s" % (nbox, time.time() - t0), flush=True)


main()
