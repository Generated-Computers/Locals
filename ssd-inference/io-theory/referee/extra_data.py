"""Referee: hazard anomalies by text; rho(w) of Table 3; monotonicity of block cost in A; table 3 arithmetic."""
import numpy as np
from common import *
tie = 'apart'
ch = choices(GEN_ORDER, tie)
# --- hazard per text at gaps 56..60
print('share of gaps equal to x among gaps >= x (hazard), per text')
for nm in GEN_ORDER:
    a = ch[nm] + (np.arange(L) * E)[None, :, None]; T = a.shape[0]
    seq = a.reshape(-1); tok = np.repeat(np.arange(T), L * K)
    o = np.argsort(seq, kind='stable'); same = seq[o][1:] == seq[o][:-1]
    g = (tok[o][1:] - tok[o][:-1])[same]
    cnt = np.bincount(g, minlength=70)
    atr = len(g) - np.cumsum(cnt) + cnt
    print(f'  {nm:16s}', ' '.join(f'{x}:{cnt[x]/atr[x]:.4f}' for x in (6, 7, 28, 29, 56, 57, 58, 59)))
# --- rho(w)
print('rho(w): distinct experts per row for chunks of w rows, a layer at a time, no cache')
def rho(names, w, full_only):
    tot = 0; rows = 0; vals = []
    for nm in names:
        a = ch[nm]; T = a.shape[0]
        for lo in range(0, T, w):
            b = a[lo:lo + w]
            if full_only and len(b) < w: continue
            u = sum(len(np.unique(b[:, l])) for l in range(L))
            tot += u; rows += len(b); vals.append(u / len(b))
    return tot / rows
R = {}
for w in (1, 4, 8, 16, 64, 256, 1024):
    R[w] = rho(GEN_ORDER, w, True)
    print(f'  w={w:5d}: ten texts full chunks {R[w]:.1f}; ten texts all chunks {rho(GEN_ORDER, w, False):.1f}; six texts {rho(READ6, w, True):.1f}')
print('Table 3: cost per confirmed token w*rho*(1-p)/(1-p^w)')
note = {1: 320, 4: 199, 8: 154, 16: 116, 64: 56, 256: 22, 1024: 7.5}
for p in (0.8, 0.9, 0.95, 0.99, 0.999, 1.0):
    def cost(r):
        return {w: (r[w] if p == 1 else w * r[w] * (1 - p) / (1 - p ** w)) for w in r}
    c1 = cost(note); c2 = cost(R)
    b1 = min(c1, key=c1.get); b2 = min(c2, key=c2.get)
    print(f'  p={p}: from the rho printed in the caption: best w={b1} cost {c1[b1]:.1f}; from recomputed rho: best w={b2} cost {c2[b2]:.1f}; 174/cost = {174/c1[b1]:.2f}')
# --- is the block cost monotone in A ?
print('block cost sum u(b_i) per token on the six texts for consecutive A; non-monotone steps:')
def cost(A):
    return sum(sum(len(np.unique(ch[n][s:s + A, l])) for l in range(L)) for n in READ6 for s in range(0, 1024, A)) / (6 * 1024)
prev = None; bad = []
for A in list(range(1, 80)) + [100, 127, 128, 129, 255, 256, 257, 300, 341, 342, 400, 511, 512, 513, 600, 700, 800, 900, 1000, 1023, 1024]:
    c = cost(A)
    if prev is not None and c > prev[1] + 1e-12: bad.append((prev[0], round(prev[1], 3), A, round(c, 3)))
    prev = (A, c)
print('  ', bad)
