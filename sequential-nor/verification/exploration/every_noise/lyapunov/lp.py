# small LP: maximize c.x subject to A x <= b, x free. Solved through the dual (min b.y, A^T y = c, y >= 0)
# by a two-phase tableau simplex; returns x (the multipliers) or None.
def solve(A,b,c,eps=1e-9,maxit=5000):
    m=len(A); n=len(c)
    # dual: n equality rows, m nonneg vars y, plus n artificials; rows with c_i<0 are negated
    rows=[]
    for i in range(n):
        sgn=1 if c[i]>=0 else -1
        rows.append(([sgn*A[j][i] for j in range(m)], sgn*c[i], sgn))
    N=m+n
    T=[r[0]+[1.0 if k==i else 0.0 for k in range(n)]+[r[1]] for i,r in enumerate(rows)]
    basis=[m+i for i in range(n)]
    def pivot(r,col):
        pv=T[r][col]; T[r]=[v/pv for v in T[r]]
        for i in range(len(T)):
            if i!=r and abs(T[i][col])>0:
                f=T[i][col]; Ti=T[i]; Tr=T[r]; T[i]=[Ti[k]-f*Tr[k] for k in range(N+1)]
        basis[r]=col
    def run(cost):
        for it in range(maxit):
            # reduced costs
            cb=[cost[basis[i]] for i in range(n)]
            best=-eps; col=-1
            for k in range(N):
                if k in basis: continue
                rc=cost[k]-sum(cb[i]*T[i][k] for i in range(n))
                if rc<best: best=rc; col=k
            if col<0: return True
            r=-1; br=None
            for i in range(n):
                if T[i][col]>eps:
                    q=T[i][N]/T[i][col]
                    if br is None or q<br-1e-12: br=q; r=i
            if r<0: return False  # unbounded dual => primal infeasible
            pivot(r,col)
        return True
    cost1=[0.0]*m+[1.0]*n
    run(cost1)
    if sum(T[i][N] for i in range(n) if basis[i]>=m)>1e-7: return None   # dual infeasible => primal unbounded
    cost2=list(b)+[1e6]*n
    ok=run(cost2)
    if not ok: return None
    # multipliers: x_i = sgn_i * (c_B B^-1)_i ; B^-1 columns are the artificial columns
    cb=[cost2[basis[i]] for i in range(n)]
    x=[]
    for i in range(n):
        val=sum(cb[r]*T[r][m+i] for r in range(n))
        x.append(val*rows[i][2])
    return x
