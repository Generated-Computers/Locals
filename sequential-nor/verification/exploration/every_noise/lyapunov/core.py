# Single-copy machinery on a ring of even width W (co-moving frame, checkerboard picture).
# Cell c: AND if c even, OR if c odd. Sweep: new(c) = op_c(new(c-1), in(c)), in(c) = old(c+1),
# or forced (AND: 0, OR: 1; prob eps*d) or pass (AND: 1, OR: 0; prob eps*(1-d)).
import itertools, random
def sweep(old, noise=None):
    W=len(old); noise=noise or {}
    def inp(c):
        if c in noise:
            t=noise[c]
            if t=='F': return 0 if c%2==0 else 1
            return 1 if c%2==0 else 0
        return old[(c+1)%W]
    # find a forcing cell to start: AND with input 0 or OR with input 1
    start=None
    for c in range(W):
        v=inp(c)
        if (c%2==0 and v==0) or (c%2==1 and v==1): start=c; break
    if start is None: return None
    new=[0]*W; new[start]= 0 if start%2==0 else 1
    for k in range(1,W):
        c=(start+k)%W; v=inp(c); p=new[(c-1)%W]
        new[c]= (p and v) if c%2==0 else (p or v)
        new[c]=int(new[c])
    return new
def inC(y):  # up-steps only at odd cells, down-steps only at even cells (ring)
    W=len(y)
    for c in range(W):
        a,b=y[(c-1)%W],y[c]
        if a==0 and b==1 and c%2==0: return False
        if a==1 and b==0 and c%2==1: return False
    return True
def domains(y):
    W=len(y); walls=[c for c in range(W) if y[c]!=y[(c-1)%W]]
    if not walls: return []
    out=[]
    for i,w in enumerate(walls):
        nxt=walls[(i+1)%len(walls)]; L=(nxt-w)%W or W
        out.append((w,L,y[w]))
    return out
def raises(y):
    # minimal raises y -> y' >= y with y' in C, differing in 1 or 2 cells
    W=len(y); res=[]
    zeros=[c for c in range(W) if y[c]==0]
    for c in zeros:
        z=list(y); z[c]=1
        if inC(z): res.append(z)
    for c in zeros:
        c2=(c+1)%W
        if y[c2]==0:
            z=list(y); z[c]=1; z[c2]=1
            if inC(z): 
                # exclude if a single raise already lies between
                z1=list(y); z1[c]=1; z2=list(y); z2[c2]=1
                if not inC(z1) and not inC(z2): res.append(z)
    return res
