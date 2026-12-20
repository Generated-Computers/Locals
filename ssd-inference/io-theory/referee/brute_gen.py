"""Referee: generation order. Exhaustive optimum (free order inside a cell, any evictions) on tiny instances against
 - the floor F + G - K(CN) of Theorem 6 (must never exceed the optimum), also with K(C(N-1));
 - furthest-next-use on a fixed order (>= optimum);
 - Proposition 7: LRU <= C/(C-h-k+2) Q*_h + C; and its first claim, 'LRU never evicts an item of the cell
   being evaluated' (checked for a fixed order inside the cell and for the order 'present items first').
"""
import sys, random, heapq, itertools
from collections import OrderedDict


def opt_free(cells, C):
    """cells: list of tuples of items. min fetches, free order in a cell, room C (C>=1)."""
    N = len(cells)

    def close(n, mask, cache):
        while n < N:
            cell = cells[n]
            for j, x in enumerate(cell):
                if not (mask >> j) & 1 and x in cache:
                    mask |= 1 << j
            if mask == (1 << len(cell)) - 1:
                n += 1; mask = 0
            else:
                break
        return n, mask
    s = close(0, 0, frozenset())
    dist = {(s, frozenset()): 0}
    pq = [(0, 0, s, frozenset())]; c = 0
    while pq:
        d, _, (n, mask), cache = heapq.heappop(pq)
        if dist[((n, mask), cache)] < d:
            continue
        if n == N:
            return d
        for j, x in enumerate(cells[n]):
            if (mask >> j) & 1:
                continue
            opts = [cache | {x}] if len(cache) < C else [(cache - {y}) | {x} for y in cache]
            for nc in opts:
                ns = close(n, mask | (1 << j), nc)
                key = (ns, nc)
                if dist.get(key, 1 << 30) > d + 1:
                    dist[key] = d + 1; c += 1
                    heapq.heappush(pq, (d + 1, c, ns, nc))


def floor_bound(cells, C, Nmult=None):
    last = {}; gaps = []; F = 0
    for n, cell in enumerate(cells):
        for x in cell:
            if x in last:
                gaps.append(n - last[x])
            else:
                F += 1
            last[x] = n
    N = len(cells)
    def K(S):
        k = 0; tot = 0
        for g in sorted(gaps):
            if tot + g <= S:
                tot += g; k += 1
            else:
                break
        return k
    return F + len(gaps) - K(C * N), F + len(gaps) - K(C * (N - 1))


def belady(seq, C):
    nxt = [None] * len(seq); last = {}
    for i in range(len(seq) - 1, -1, -1):
        nxt[i] = last.get(seq[i], 1 << 30); last[seq[i]] = i
    cache = {}; miss = 0
    for i, x in enumerate(seq):
        if x not in cache:
            miss += 1
            if len(cache) >= C:
                y = max(cache, key=lambda z: cache[z]); del cache[y]
        cache[x] = nxt[i]
    return miss


def lru_cells(cells, C, hits_first):
    od = OrderedDict(); miss = 0; evicted_own = 0; evicted_pending = 0
    for cell in cells:
        order = list(cell)
        if hits_first:
            order = [x for x in cell if x in od] + [x for x in cell if x not in od]
        done = set()
        for x in order:
            if x in od:
                od.move_to_end(x)
            else:
                miss += 1
                if len(od) >= C:
                    y, _ = od.popitem(last=False)
                    if y in cell:
                        evicted_own += 1
                        if y not in done:
                            evicted_pending += 1
                od[x] = 1
            done.add(x)
    return miss, evicted_own, evicted_pending


if __name__ == '__main__':
    random.seed(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
    trials = int(sys.argv[2]) if len(sys.argv) > 2 else 600
    v_floor = v_floor1 = 0; tight = 0; order_matters = {True: 0, False: 0}; ex_order = None
    v_lru = 0; own_fixed = own_hits = 0; ex_own = None; worst_ratio = 0; n_ck = 0
    gapsum = 0
    for it in range(trials):
        L = random.randint(1, 3); E = random.randint(2, 5); k = random.randint(1, min(3, E)); T = random.randint(2, 6)
        C = random.randint(1, 6)
        cells = []
        for t in range(T):
            for l in range(L):
                cells.append(tuple((l, e) for e in random.sample(range(E), k)))     # random fixed order in the cell
        o = opt_free(cells, C)
        f, f1 = floor_bound(cells, C)
        if f > o: v_floor += 1; print('FLOOR VIOLATION', cells, C, f, o)
        if f1 > o: v_floor1 += 1; print('FLOOR (C(N-1)) VIOLATION', cells, C, f1, o)
        if f1 == o: tight += 1
        gapsum += o - f1
        seq = [x for cell in cells for x in cell]
        b = belady(seq, C)
        assert b >= o
        if b > o:
            order_matters[C >= k] += 1
            if C >= k and ex_order is None:
                ex_order = (cells, C, 'fixed-order furthest-next-use', b, 'free-order optimum', o)
        if C >= k:
            n_ck += 1
            m, own, pend = lru_cells(cells, C, False)
            mh, ownh, pendh = lru_cells(cells, C, True)
            if own:
                own_fixed += 1
                if ex_own is None: ex_own = (cells, C, 'evictions of an item of the current cell', own, 'of them not yet applied', pend)
            if ownh: own_hits += 1
            for h in range(1, C - k + 2):
                q = opt_free(cells, h)
                for mm in (m, mh):
                    if mm > C / (C - h - k + 2) * q + C + 1e-9:
                        v_lru += 1; print('PROP 7 VIOLATION', cells, C, h, mm, q)
    print(f'trials {trials}')
    print(f'Theorem 6: floor above the optimum: {v_floor} (with K(C(N-1)): {v_floor1}); floor equal to optimum in {tight}; mean optimum - floor {gapsum/trials:.2f}')
    print(f'fixed-order furthest-next-use above the free-order optimum: {order_matters[True]} times with C>=k, {order_matters[False]} with C<k; example with C>=k: {ex_order}')
    print(f'Proposition 7 (C>=k, {n_ck} trials): bound violated {v_lru} times')
    print(f'  LRU in a fixed order evicted an item of the current cell in {own_fixed} trials; LRU "present first" in {own_hits} trials')
    print(f'  example: {ex_own}')
