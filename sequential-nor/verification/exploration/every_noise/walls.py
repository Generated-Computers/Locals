# co-moving frame, checkerboard picture: AND at even columns, OR at odd columns.
# new(c) = AND/OR(new(c-1), in(c)), in(c) = old(c+1) [no noise], 0/1 forced [AND: 0, OR: 1] (prob eps*d), pass [AND: 1, OR: 0] (prob eps*(1-d))
# Enumerate noise patterns with at most K noisy cells in a window; report the law of the new configuration, as polynomials in e=eps, d.
import itertools, sys
from fractions import Fraction
from collections import defaultdict
def step(old, noise, lo):
    # old: dict col->bit over a range; columns outside are extended by the end values; noise: dict col->'F'/'P'
    cols=sorted(old); a,b=cols[0],cols[-1]
    def O(c): return old[min(max(c,a),b)]
    new={}; prev=O(a-1)  # far left is stable
    for c in range(a,b+1):
        andc=(c%2==0)
        if c in noise: inp = (0 if andc else 1) if noise[c]=='F' else (1 if andc else 0)
        else: inp=O(c+1)
        v=(prev and inp) if andc else (prev or inp)
        new[c]=int(v); prev=new[c]
    return new
def walls(cfg):
    cols=sorted(cfg); return [c for c in cols[1:] if cfg[c]!=cfg[c-1]]  # wall at c: between c-1 and c
def law(old, win, K):
    res=defaultdict(lambda: defaultdict(int))  # outcome -> {(i,j): coeff} for eps^i * monomials in d... keep (nF,nP)
    for k in range(K+1):
        for cells in itertools.combinations(win,k):
            for kinds in itertools.product('FP',repeat=k):
                nz=dict(zip(cells,kinds)); new=step(old,nz,None)
                key=tuple(walls(new)); nF=kinds.count('F'); nP=kinds.count('P')
                res[key][(k,nF,nP)]+=1
    return res
def show(res, maxorder):
    # probability of pattern with k noisy cells among N window cells: eps^k d^nF (1-d)^nP (1-eps)^(N-k); print leading terms
    for key,v in sorted(res.items(), key=lambda kv: min(t[0] for t in kv[1])):
        terms=sorted(v.items())
        s=' + '.join(f"{c}*e^{k} d^{f} (1-d)^{p}" for (k,f,p),c in terms if k<=maxorder)
        print(key, ':', s)
if __name__=='__main__':
    # isolated 1-domain [a,b] with a,b odd in a sea of 0
    W=40; a,b=11,25
    old={c:(1 if a<=c<=b else 0) for c in range(0,W)}
    print('old walls', walls(old))
    res=law(old, range(2,W-2), 2); show(res,2)
