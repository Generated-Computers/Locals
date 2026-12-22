"""Referee: more instances for Theorem 3: structured (segments), larger E; and an instance where the 1/2 is needed."""
import random, sys
from brute_read import solve, bounds
# the factor 1/2 cannot be dropped: segments X | Y Y | Z against aligned blocks of A = 2
L = 7
B = [[(0,)] * L, [(1,)] * L, [(1,)] * L, [(2,)] * L]
B = [[B[t][l] for l in range(L)] for t in range(4)]
opt = solve(B, 4, L, 1, 2, 1)
print('segments X|YY|Z, A=2, C=1, L=7, k=1: optimum', opt, ' (ub, thm lb, max(even,odd), sum without 1/2, u([T])) =', bounds(B, 4, L, 2, 1))
random.seed(5)
viol = 0; n = 0; below = 0; ratios = []
for it in range(250):
    T = random.randint(3, 7); L = random.randint(2, 4); E = random.randint(3, 7); k = random.randint(1, 2)
    A = random.randint(1, 3); C = random.randint(1, 2)
    # segments of random length, each with its own expert pool of size k or k+1
    B = []; t = 0
    while t < T:
        seglen = random.randint(1, 3)
        pool = [random.sample(range(E), min(E, k + random.randint(0, 1))) for l in range(L)]
        for _ in range(seglen):
            if t < T:
                B.append([tuple(sorted(random.sample(pool[l], k))) for l in range(L)]); t += 1
    opt = solve(B, T, L, k, A, C)
    ub, lb, lbmax, full, triv = bounds(B, T, L, A, C)
    n += 1
    if opt < lb - 1e-9 or opt < lbmax or opt > ub or opt < triv:
        viol += 1; print('VIOLATION', T, L, E, k, A, C, B, opt, ub, lb, lbmax, triv)
    if opt < full: below += 1
    if lb > 0: ratios.append((ub / lb, opt / lb, ub / opt))
print(f'{n} structured instances: violations {viol}; optimum below the sum without 1/2: {below}')
if ratios:
    print('where lb>0: max ub/lb %.2f, max opt/lb %.2f, min opt/lb %.2f, max ub/opt %.2f' % (max(r[0] for r in ratios), max(r[1] for r in ratios), min(r[1] for r in ratios), max(r[2] for r in ratios)))
