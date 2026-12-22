"""Referee: Table 1 (reading in blocks) recomputed."""
import sys, numpy as np
from collections import OrderedDict
from common import *

tie = sys.argv[1] if len(sys.argv) > 1 else 'low'
ch = choices(READ6, tie)


def block_stats(c, A):
    """c: (T, 40, 8). returns list over blocks of (u, u') ."""
    T = c.shape[0]
    out = []
    for s in range(0, T, A):
        b = c[s:s + A]
        per_layer = [len(np.unique(b[:, l, :])) for l in range(L)]
        out.append((sum(per_layer), sum(per_layer[:-1])))
    return out


print('tie rule', tie)
Ttot = sum(ch[n].shape[0] for n in READ6)
print('A  upper/token  lb(C=1)  lb(C=256)  factor@256  | lb with u instead of u\' (C=1) | trivial lb u([T])/T')
triv = sum(block_stats(ch[n], 10 ** 9)[0][0] for n in READ6) / Ttot
for A in (16, 64, 256, 512, 1024):
    up = 0; lb1 = 0; lb256 = 0; lbu = 0
    for n in READ6:
        st = block_stats(ch[n], A)
        up += sum(u for u, _ in st)
        lb1 += 0.5 * sum(max(up_ - 1, 0) for _, up_ in st)
        lb256 += 0.5 * sum(max(up_ - 256, 0) for _, up_ in st)
        lbu += 0.5 * sum(max(u - 1, 0) for u, _ in st)
    print(f'{A:5d} {up/Ttot:8.2f} {lb1/Ttot:8.2f} {lb256/Ttot:8.2f} {up/max(lb256,1e-9):6.3f} | {lbu/Ttot:8.2f} | {triv:6.2f}')


def lru(seq, C):
    od = OrderedDict(); miss = 0
    for x in seq:
        if x in od:
            od.move_to_end(x)
        else:
            miss += 1
            if len(od) >= C:
                od.popitem(last=False)
            od[x] = 1
    return miss


off = (np.arange(L) * E)[None, :, None]
for mode in ('each text separately, empty start', 'six texts concatenated'):
    print('LRU token order,', mode)
    for C in (256, 512, 1024, 2048):
        if mode.startswith('each'):
            m = sum(lru((ch[n] + off).reshape(-1).tolist(), C) for n in READ6)
        else:
            m = lru(np.concatenate([(ch[n] + off) for n in READ6]).reshape(-1).tolist(), C)
        print(f'   C={C}: {m/Ttot:.2f}')
