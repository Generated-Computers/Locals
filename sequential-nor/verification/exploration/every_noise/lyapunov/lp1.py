# first-order LP on clean (MIS) ring configurations: Phi = ones + sum_{1-dom} a(L) - sum_{0-dom} a(L)
import sys; sys.path.insert(0,'.')
from core import *
from lp import solve
W=int(sys.argv[1]); LS=[3,5,7,9]; NV=len(LS)+1   # a3,a5,a7,a9,a_inf (L>=11)
def mis_confs(W):
    out=[]
    for m in range(1<<W):
        y=[(m>>i)&1 for i in range(W)]
        if not inC(y): continue
        ds=domains(y)
        if all(L>=3 for (_,L,_) in ds): out.append(tuple(y))
    return out
def feat(m):  # Phi(m) = ones + f.a
    f=[0.0]*NV
    for (_,L,v) in domains(list(m)):
        k=LS.index(L) if L in LS else NV-1
        f[k]+= 1 if v==1 else -1
    return sum(m), f
confs=mis_confs(W); print('clean configurations',len(confs))
def J1(y):   # returns (constF, featF, constP, featP): first-order drift = d*(F) + (1-d)*(P)
    o0,f0=feat(y); out=[]
    for t in 'FP':
        cst=0.0; fv=[0.0]*NV
        for c in range(W):
            s2=sweep(sweep(list(y),{c:t}))
            o,f=feat(s2); cst+=o-o0
            for k in range(NV): fv[k]+=f[k]-f0[k]
        out.append((cst,fv))
    return out
J={y:J1(y) for y in confs}; FE={y:feat(y) for y in confs}
A=[]; b=[]
for y in confs:
    for z in confs:
        if y==z or any(p>q for p,q in zip(y,z)): continue
        for d in (1/3,1/2):
            # J1(z)-J1(y) <= 0
            row=[0.0]*NV; cst=0.0
            for (wt,idx) in ((d,0),(1-d,1)):
                cz,fz=J[z][idx]; cy,fy=J[y][idx]; cst+=wt*(cz-cy)
                for k in range(NV): row[k]+=wt*(fz[k]-fy[k])
            A.append(row+[0.0]); b.append(-cst)
        # monotone: Phi(z)-Phi(y) >= t*(ones diff), maximise t
        oz,fz=FE[z]; oy,fy=FE[y]; do=oz-oy
        A.append([-(fz[k]-fy[k]) for k in range(NV)]+[do]); b.append(do)
for k in range(NV):
    r=[0.0]*(NV+1); r[k]=1; A.append(r); b.append(10.0)
    r=[0.0]*(NV+1); r[k]=-1; A.append(r); b.append(10.0)
r=[0.0]*(NV+1); r[NV]=1; A.append(r); b.append(1.0)
print('constraints',len(A))
x=solve(A,b,[0.0]*NV+[1.0])
print('solution (a3,a5,a7,a9,a_inf, t):',None if x is None else [round(v,4) for v in x])
