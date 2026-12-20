import itertools, random
from fractions import Fraction as Fr
rng = random.Random(1)
def rec(T, named, q, nu):
    # tokens 1..T ; arrays index 0..T
    Z=[Fr(0)]*(T+1); U=[Fr(0)]*(T+1); D=[Fr(0)]*(T+1); m=[None]*(T+2); k=[None]*(T+1)
    for t in range(T-1,-1,-1):
        m[t+1] = min(q[t+1]+D[t+1],1) if named[t+1] else D[t+1]
        D[t] = max(Fr(0), m[t+1]-nu); k[t]=m[t+1]-nu
        # independent Z,U
    # compute Z,U directly (independent of D)
    Z=[Fr(0)]*(T+1); U=[Fr(0)]*(T+1)
    for t in range(T-1,-1,-1):
        Z[t] = min(q[t+1]+Z[t+1], 1+U[t+1]) if named[t+1] else Z[t+1]
        U[t] = min(Z[t], nu+U[t+1])
    return Z,U,D,m,k
def brute(T, named, q, nu, start_held, anyread):
    # h[t]=held between t-1 and t (t=1..T; h[1]=start_held), r[t]=read at t
    best=None
    for hb in itertools.product((0,1), repeat=T-1):
        h=[None,start_held]+list(hb)   # h[1..T]
        for rb in itertools.product((0,1), repeat=T):
            r=[None]+list(rb); ok=True; c=Fr(0)
            for t in range(1,T+1):
                if r[t] and h[t]: ok=False;break
                if r[t] and not named[t] and not anyread: ok=False;break
                if t<T and h[t+1] and not (h[t] or r[t]): ok=False;break
                c+=r[t]
                if t>=2 and h[t]: c+=nu
                if named[t] and not h[t] and not r[t]: c+=q[t]
            if ok and (best is None or c<best): best=c
    return best
def inst(T, grid):
    named=[None]+[rng.random()<0.5 for _ in range(T)]
    if grid:
        q=[None]+[Fr(rng.randint(0,24),8) if named[t] else Fr(0) for t in range(1,T+1)]
        nu=rng.choice([Fr(0),Fr(0),Fr(1,16),Fr(1,8),Fr(1,4),Fr(1,2),Fr(1),Fr(3,2)])
    else:
        q=[None]+[Fr(rng.random()*3).limit_denominator(10**6) if named[t] else Fr(0) for t in range(1,T+1)]
        nu=rng.choice([Fr(0),Fr(rng.random()*0.3).limit_denominator(10**6),Fr(rng.random()*1.5).limit_denominator(10**6)])
    return named,q,nu
def rulecost(T,named,q,nu,ahat,khat,strict_read=True):
    held=False;c=Fr(0);met=[]
    for t in range(1,T+1):
        if named[t] and not held:
            if ahat[t]>0: c+=1; held=True; met.append(('a',t,True))
            else: c+=q[t]; met.append(('a',t,False))
        if held and t<T:
            if khat[t]>0: c+=nu; met.append(('k',t,True))
            else: held=False; met.append(('k',t,False))
    return c,met
N=0; mx=Fr(0); bad=[]
stats=dict(Z0=0,U0=0,any=0,rule=0,t6eq=0,t6=0,p2=0)
for it in range(6000):
    T=rng.randint(1,8) if it%10 else rng.randint(9,10)
    if T>=9 and it%40: T=8
    named,q,nu=inst(T, it%2==0)
    Z,U,D,m,k=rec(T,named,q,nu); N+=1
    # D identity
    for t in range(T+1):
        if D[t]!=Z[t]-U[t]: bad.append(('Did',T,named,q,nu,t))
    if T<=7 or it%7==0:
        b0=brute(T,named,q,nu,0,False); 
        if b0!=Z[0]: bad.append(('Z0',T,named,q,nu,b0,Z[0]))
        stats['Z0']+=1
        if T<=7:
            ba=brute(T,named,q,nu,0,True)
            if ba!=Z[0]: bad.append(('anyread',T,named,q,nu,ba,Z[0]))
            stats['any']+=1
        # U_0: held after token 0 -> keep (pay nu, h1=1) or drop
        b1=brute(T,named,q,nu,1,False)
        u0=min(b0, nu+b1) 
        if u0!=U[0]: bad.append(('U0',T,named,q,nu,u0,U[0]))
        stats['U0']+=1
    # rule with true advantages (strict)
    a=[None]+[q[t]+D[t]-1 for t in range(1,T+1)]
    kk=[None]+[k[t] if t<T else Fr(-1) for t in range(1,T+1)]
    c,_=rulecost(T,named,q,nu,a,kk); stats['rule']+=1
    if c!=Z[0]: bad.append(('rule',T,named,q,nu,c,Z[0]))
    # keep iff D_t>0 identical to k>0; fine
    # Theorem 6
    for rep in range(5):
        sc=rng.choice([0.05,0.3,1,3])
        ah=[None]+[a[t]+Fr(rng.gauss(0,sc)).limit_denominator(10**6) if rng.random()<.8 else Fr(0) for t in range(1,T+1)]
        kh=[None]+[kk[t]+Fr(rng.gauss(0,sc)).limit_denominator(10**6) if rng.random()<.8 else Fr(0) for t in range(1,T+1)]
        c,met=rulecost(T,named,q,nu,ah,kh)
        wrong=Fr(0);tot=Fr(0)
        for typ,t,act in met:
            adv=a[t] if typ=='a' else kk[t]; est=ah[t] if typ=='a' else kh[t]
            if (adv>0 and not act) or (adv<0 and act): wrong+=abs(adv)
            tot+=abs(est-adv)
        stats['t6']+=1
        if c!=Z[0]+wrong: bad.append(('t6eq',T,named,q,nu,c,Z[0]+wrong))
        if c>Z[0]+tot: bad.append(('t6',T,named,q,nu,c,Z[0]+tot))
    # Prop 2
    for t in range(T+1):
        nxt=[u for u in range(t+1,T+1) if named[u]]
        ub=max(Fr(0),1-nu*(nxt[0]-t)) if nxt else Fr(0)
        if not (0<=D[t]<=ub): bad.append(('2a',T,named,q,nu,t,D[t],ub))
        if D[t]>sum(q[u] for u in range(t+1,T+1)): bad.append(('2b',T,named,q,nu,t))
    nu2=nu+Fr(rng.random()).limit_denominator(1000)
    D2=rec(T,named,q,nu2)[2]
    if any(D2[t]>D[t] for t in range(T+1)): bad.append(('2c-nu',T,named,q,nu,nu2))
    q2=[None]+[q[t]+(Fr(rng.random()).limit_denominator(1000) if named[t] else 0) for t in range(1,T+1)]
    D3=rec(T,named,q2,nu)[2]
    if any(D3[t]<D[t] for t in range(T+1)): bad.append(('2c-q',T,named,q,nu))
    stats['p2']+=1
print(N,stats,len(bad)); print(bad[:5])
# Lipschitz constant of D_0 in nu
worst=0
for it in range(2000):
    T=rng.randint(2,10); named,q,nu=inst(T,False); e=Fr(1,10**4)
    a_=rec(T,named,q,nu)[2][0]; b_=rec(T,named,q,nu+e)[2][0]
    worst=max(worst,float((a_-b_)/e))
print('max |dD_0/dnu| seen',worst)
