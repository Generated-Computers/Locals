import itertools, random
from fractions import Fraction as Fr
rng=random.Random(7)
def Z0(T,named,q,nu):
    Z=Fr(0);U=Fr(0)
    for t in range(T-1,-1,-1):
        Zn=min(q[t+1]+Z,1+U) if named[t+1] else Z
        U=min(Zn,nu+U); Z=Zn
    return Z
bad=0;n=0;tight=Fr(100);badT1=0
for it in range(3000):
    E=rng.randint(1,4);T=rng.randint(1,6);C=rng.randint(1,E)
    named=[[None]+[rng.random()<.6 for _ in range(T)] for e in range(E)]
    q=[[None]+[Fr(rng.randint(0,24),8) if named[e][t] else Fr(0) for t in range(1,T+1)] for e in range(E)]
    subs=[s for s in itertools.product((0,1),repeat=E)]
    # V[s]=min cost of tokens t..T given held set s entering token t (|s|<=C); reads anywhere allowed
    V={s:Fr(0) for s in subs if sum(s)<=C}
    for t in range(T,0,-1):
        W={}
        for s in V:
            best=None
            for r in subs:           # read set, disjoint from s
                if any(r[e] and s[e] for e in range(E)): continue
                c=sum(r)+sum(q[e][t] for e in range(E) if named[e][t] and not s[e] and not r[e])
                av=[s[e] or r[e] for e in range(E)]
                for s2 in V:
                    if all(av[e] or not s2[e] for e in range(E)):
                        v=c+V[s2]
                        if best is None or v<best: best=v
            W[s]=best
        V=W
    opt=V[tuple([0]*E)]; n+=1
    for nu in [Fr(0),Fr(1,16),Fr(1,8),Fr(1,4),Fr(1,2),Fr(1)]:
        z=sum(Z0(T,named[e],q[e],nu) for e in range(E))
        if opt<z-nu*C*T: bad+=1
        if opt<z-nu*C*(T-1): badT1+=1
        tight=min(tight,opt-(z-nu*C*(T-1)))
print(n,'instances x6 nu; violations',bad,'violations with T-1',badT1,'min slack (T-1 form)',tight)
