"""Referee: the random-function game of Theorem 14, simulated. Phi is sampled lazily. Strategies (each pass names
at most B sequences, chosen from the answers of earlier passes only):
  path    : the known prefix p, then p+g1, p+g1g2, ... with fixed guesses (a chain, as in a pass of w=B rows)
  breadth : p, then the extensions of p in breadth-first order (all one-token extensions, then two-token ones, ...)
  mixed   : p, min(V, B//2) one-token extensions, and below the first of them a chain
  memo    : breadth, but sequences already asked in earlier passes are not asked again (their slots go deeper)
D = number of determined tokens after R passes; the theorem says E D <= R (1 + B/V)."""
import random, itertools, sys
random.seed(1)

def play(V, B, R, strat):
    phi = {}
    def ask(q):
        if q not in phi: phi[q] = random.randrange(V)
        return phi[q]
    asked = set()
    def determined():
        p = (); j = 0
        while p in asked:
            p = p + (phi[p],); j += 1
        return j, p          # j tokens determined; p = (a_1..a_j) is the first true prefix not asked
    for r in range(R):
        j, p = determined()
        qs = []
        if strat == 'path':
            q = p
            for i in range(B):
                qs.append(q); q = q + (0,)
        elif strat in ('breadth', 'memo'):
            depth = 0
            while len(qs) < B:
                for ext in itertools.product(range(V), repeat=depth):
                    q = p + ext
                    if strat == 'memo' and q in asked: continue
                    qs.append(q)
                    if len(qs) >= B: break
                depth += 1
                if depth > 12: break
        elif strat == 'mixed':
            qs.append(p)
            for v in range(min(V, B // 2)):
                qs.append(p + (v,))
            q = p + (0, 0)
            while len(qs) < B:
                qs.append(q); q = q + (0,)
        qs = qs[:B]
        for q in qs: ask(q)          # answers arrive after the whole pass is named
        asked.update(qs)
    return determined()[0]

trials = 3000
worst = 0
print('V  B  R | bound R(1+B/V) | mean D: path breadth mixed memo')
for V in (2, 3, 8):
    for B in (1, 2, 4, 8, 32):
        for R in (1, 3, 6):
            bound = R * (1 + B / V)
            means = []
            for s in ('path', 'breadth', 'mixed', 'memo'):
                m = sum(play(V, B, R, s) for _ in range(trials)) / trials
                means.append(m); worst = max(worst, m / bound)
            flag = ' VIOLATION' if max(means) > bound * 1.02 else ''
            print(f'{V:2d} {B:2d} {R:2d} | {bound:7.2f} | ' + ' '.join(f'{m:6.3f}' for m in means) + flag)
print('largest mean D / bound:', round(worst, 3))
