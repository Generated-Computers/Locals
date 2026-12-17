"""diag_firstorder.py: the diagonal automaton (Definition 174) to first order in eps, by enumerating single noise events.

A configuration is a list over sites 0..N-1 of 0, 1, 2 (= '?'), with '?' outside.  One step without noise is
z_i = NOR_K(y_{i-1}, y_i).  A noise event (step k of a double step, site s, type 'firm' -> 0 or 'not' -> NOT_K(y_{s-1}))
replaces z_s.  For a configuration y at an even time we run R double steps with the event in the first one and
compare with the noiseless run: the change in the number of '?' and the moves of the interfaces.
To first order the rate of an event is eps*d (firm) or eps*(1-d) (not) per site and step.
"""
import random, sys

def nor(a, b):
    if a == 1 or b == 1: return 0
    if a == 0 and b == 0: return 1
    return 2

def notk(a):
    return 2 if a == 2 else 1 - a

def step(y, event=None):
    z = [2] * len(y)
    for i in range(1, len(y)):
        z[i] = nor(y[i - 1], y[i])
    if event is not None:
        s, typ = event
        z[s] = 0 if typ == 'firm' else notk(y[s - 1])
    return z

def run(y, R, ev=None):
    """R double steps; ev = (k, s, typ) puts the event in step k (0 or 1) of the first double step."""
    for r in range(R):
        for k in range(2):
            y = step(y, (ev[1], ev[2]) if (ev is not None and r == 0 and k == ev[0]) else None)
    return y

def interfaces(y):
    """left edges, right edges, walls (positions i+1/2 as i) of a configuration."""
    L, Rr, W = [], [], []
    for i in range(len(y) - 1):
        a, b = y[i], y[i + 1]
        if a == 2 and b != 2: L.append(i)
        elif a != 2 and b == 2: Rr.append(i)
        elif a != 2 and b != 2 and a != b: W.append(i)
    return L, Rr, W

def first_order(y, R=4):
    """sum over single events of the change in the number of '?', split by type: returns (S_firm, S_not)."""
    base = run(y, R)
    nb = base.count(2)
    S = {'firm': 0, 'not': 0}
    for k in range(2):
        for s in range(1, len(y)):
            for typ in ('firm', 'not'):
                S[typ] += run(y, R, (k, s, typ)).count(2) - nb
    return S['firm'], S['not']

def stable_block(runs, pad=12):
    """'?'^pad, then the runs (list of (value, length)), then '?'^pad, after one noiseless double step."""
    y = [2] * pad
    for v, l in runs: y += [v] * l
    y += [2] * pad
    return y

if __name__ == '__main__':
    random.seed(1)
    tests = {
        'uniform 0-run of 6': [(0, 6)],
        'uniform 1-run of 5': [(1, 5)],
        '0^4 1^3 0^5': [(0, 4), (1, 3), (0, 5)],
        '1^3 0^4 1^4': [(1, 3), (0, 4), (1, 4)],
        '0^3 1^3 0^3 1^3 0^3': [(0, 3), (1, 3), (0, 3), (1, 3), (0, 3)],
        'short: 0^2': [(0, 2)],
        'short: 0^2 1 0^2': [(0, 2), (1, 1), (0, 2)],
        'two blocks, gap 3': [(0, 4), (2, 3), (1, 4)],
        'two blocks, gap 1': [(0, 4), (2, 1), (0, 4)],
    }
    for name, runs in tests.items():
        y = stable_block(runs)
        # check the noiseless double step is a shift by one (stable)
        y2 = run(y, 1)
        stable = y2[1:] == y[:-1]
        f, n = first_order(y)
        print("%-28s stable=%s  first-order change of #?: firm %+d, not %+d  (eps*(d*firm+(1-d)*not))" % (name, stable, f, n))
