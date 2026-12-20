"""Referee: does any natural tie rule / in-cell order reproduce the note's simulated columns of Table 2?"""
import numpy as np, heapq, sys
from collections import OrderedDict
from common import *
def run(name, it):
    T = it.shape[0]; seq = it.reshape(-1)
    o = np.argsort(seq, kind='stable'); same = seq[o][1:] == seq[o][:-1]
    nxt = np.full(len(seq), np.iinfo(np.int64).max, dtype=np.int64); nxt[o[:-1][same]] = o[1:][same]
    seql = seq.tolist(); nxtl = nxt.tolist(); out = []
    for C in (512, 1024, 2048, 3072, 4096):
        od = OrderedDict(); miss = 0
        for x in seql:
            if x in od: od.move_to_end(x)
            else:
                miss += 1
                if len(od) >= C: od.popitem(last=False)
                od[x] = 1
        cache = {}; heap = []; bm = 0
        for i, x in enumerate(seql):
            nx = nxtl[i]
            if x not in cache:
                bm += 1
                if len(cache) >= C:
                    while True:
                        negn, y = heapq.heappop(heap)
                        if y in cache and cache[y] == -negn:
                            del cache[y]; break
            cache[x] = nx; heapq.heappush(heap, (-nx, x))
        out.append((round(bm / T, 2), round(miss / T, 2)))
    print(name, 'F', len(np.unique(seq)), '(belady, LRU):', out, flush=True)
off = (np.arange(L) * E)[None, :, None]
lgs = [logits(n).astype(np.float32) for n in GEN_ORDER]
run('argsort(-lg)[:8] raw order (gaps.py)', np.concatenate([np.argsort(-lg, axis=-1)[..., :K] for lg in lgs]) + off)
run('argpartition(-lg,7)[:8] raw order (sim.py)', np.concatenate([np.argpartition(-lg, K - 1, axis=-1)[..., :K] for lg in lgs]) + off)
run('argpartition(-lg,7)[:8] sorted (order.py)', np.concatenate([np.sort(np.argpartition(-lg, K - 1, axis=-1)[..., :K], -1) for lg in lgs]) + off)
