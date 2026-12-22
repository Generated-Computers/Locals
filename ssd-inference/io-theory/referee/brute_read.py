"""Referee: exhaustive optimum of the reading problem (Section 2 model, one-shot) with activation memory A and
room for C items, on tiny random instances; compared with the two bounds of Theorem 3 (blocks) and with u([T]).

State: per position (c, mixed, applied-mask) and the cache. Free operations (a mix, an application whose item is in
memory, starting the next position when fewer than A are in flight) are made eagerly: none of them can hurt
(each occurs once, changes no cache content, and an earlier start keeps the number in flight <= A because only
position s+1 can start next). The only choices are which missing item to fetch and what to evict.
"""
import sys, heapq, random, itertools, math


def solve(B, T, L, k, A, C):
    """B[t][l] = tuple of k experts. returns optimal number of fetches."""
    def closure(pos, cache):
        pos = list(pos)
        changed = True
        while changed:
            changed = False
            inflight = sum(1 for (c, m, a) in pos if (c > 0 or m) and c < L)
            for t in range(T):
                c, m, a = pos[t]
                if c == L:
                    continue
                if not m:
                    # mix(t, c+1): needs mix(t-1, c+1)
                    if t > 0:
                        cp, mp, _ = pos[t - 1]
                        if not (cp > c or (cp == c and mp)):
                            continue
                    if c == 0:
                        if inflight >= A:
                            continue
                        inflight += 1
                    m = True; a = 0; changed = True
                # free applications
                for j, e in enumerate(B[t][c]):
                    if not (a >> j) & 1 and (c, e) in cache:
                        a |= 1 << j; changed = True
                if a == (1 << k) - 1:
                    c += 1; m = False; a = 0; changed = True
                    if c == L:
                        inflight -= 1
                pos[t] = (c, m, a)
        return tuple(pos)

    start = closure(tuple((0, False, 0) for _ in range(T)), frozenset())
    goal = tuple((L, False, 0) for _ in range(T))
    dist = {(start, frozenset()): 0}
    pq = [(0, 0, start, frozenset())]
    cnt = 0
    while pq:
        d, _, pos, cache = heapq.heappop(pq)
        if dist.get((pos, cache), 1 << 30) < d:
            continue
        if pos == goal:
            return d
        need = set()
        for t in range(T):
            c, m, a = pos[t]
            if c < L and m:
                for j, e in enumerate(B[t][c]):
                    if not (a >> j) & 1:
                        need.add((c, e))
        for x in need:
            if len(cache) < C:
                options = [cache | {x}]
            else:
                options = [(cache - {y}) | {x} for y in cache]
            for nc in options:
                npos = closure(pos, nc)
                # after closure, items no longer needed could stay; keep cache as is
                key = (npos, nc)
                if dist.get(key, 1 << 30) > d + 1:
                    dist[key] = d + 1
                    cnt += 1
                    heapq.heappush(pq, (d + 1, cnt, npos, nc))
    raise RuntimeError('no schedule')


def u_of(B, P, L, last=True):
    tot = 0
    for l in range(L if last else L - 1):
        s = set()
        for t in P:
            s.update(B[t][l])
        tot += len(s)
    return tot


def bounds(B, T, L, A, C):
    blocks = [range(i, min(i + A, T)) for i in range(0, T, A)]
    ub = sum(u_of(B, b, L) for b in blocks)
    lb = 0.5 * sum(max(u_of(B, b, L, last=False) - C, 0) for b in blocks)
    even = sum(max(u_of(B, b, L, last=False) - C, 0) for b in blocks[0::2])
    odd = sum(max(u_of(B, b, L, last=False) - C, 0) for b in blocks[1::2])
    full = sum(max(u_of(B, b, L, last=False) - C, 0) for b in blocks)
    return ub, lb, max(even, odd), full, u_of(B, range(T), L)


if __name__ == '__main__':
    random.seed(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
    trials = int(sys.argv[2]) if len(sys.argv) > 2 else 400
    viol = 0; worst_gap = 0; worst = None; nofac = 0; ex_nofac = None; eq_ub = 0; below_triv = 0
    stats = []
    for it in range(trials):
        T = random.randint(2, 6); L = random.randint(1, 3); E = random.randint(2, 5)
        k = random.randint(1, min(2, E)); A = random.randint(1, 3); C = random.randint(1, 3)
        # clustered sets so that blocks differ
        B = [[tuple(sorted(random.sample(range(E), k))) for l in range(L)] for t in range(T)]
        opt = solve(B, T, L, k, A, C)
        ub, lb, lbmax, full, triv = bounds(B, T, L, A, C)
        if opt < lb - 1e-9 or opt < lbmax or opt > ub or opt < triv:
            viol += 1
            print('VIOLATION', dict(T=T, L=L, E=E, k=k, A=A, C=C, B=B, opt=opt, ub=ub, lb=lb, lbmax=lbmax, triv=triv))
        if opt < full:
            nofac += 1
            if ex_nofac is None or full - opt > ex_nofac[0]:
                ex_nofac = (full - opt, dict(T=T, L=L, E=E, k=k, A=A, C=C, B=B, opt=opt, sum_without_half=full, ub=ub))
        if opt == ub:
            eq_ub += 1
        if ub > opt and (worst is None or ub / opt > worst[0]):
            worst = (ub / opt, dict(T=T, L=L, E=E, k=k, A=A, C=C, B=B, opt=opt, ub=ub, lb=lb, triv=triv))
        stats.append((opt, ub, lb, triv))
    print(f'trials {trials}: violations of Theorem 3 or of u([T]): {viol}')
    print(f'optimum equals the block schedule in {eq_ub} trials; largest block/optimum: {worst}')
    print(f'optimum below the sum WITHOUT the factor 1/2 in {nofac} trials; example: {ex_nofac}')
    print('mean opt, ub, lb(thm), u([T]):', [round(sum(s[i] for s in stats) / len(stats), 2) for i in range(4)])
