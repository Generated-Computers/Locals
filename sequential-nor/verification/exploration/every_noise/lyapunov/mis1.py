import sys; sys.path.insert(0,'.')
from core import *
W=int(sys.argv[1])
def mis_confs(W):
    out=[]
    for m in range(1<<W):
        y=[(m>>i)&1 for i in range(W)]
        if not inC(y): continue
        ds=domains(y)
        if ds and all(L>=3 for (_,L,_) in ds): out.append(tuple(y))
        if not ds: out.append(tuple(y))
    return out
confs=mis_confs(W); print('MIS-type configurations:',len(confs))
def J1(y):
    s=sweep(list(y)); assert s==list(y)
    JF=JP=0
    for c in range(W):
        for t in 'FP':
            n=sweep(list(y),{c:t}); s2=sweep(n)
            v=sum(s2)-sum(y)
            if t=='F': JF+=v
            else: JP+=v
    return JF,JP
J={y:J1(y) for y in confs}
viol=0; tight=0; pairs=0
for y in confs:
    for z in confs:
        if y==z or any(a>b for a,b in zip(y,z)): continue
        pairs+=1
        dF=J[z][0]-J[y][0]; dP=J[z][1]-J[y][1]
        vs=[d*dF+(1-d)*dP for d in (1/3,1/2)]
        if max(vs)>1e-12: viol+=1; print('violation',''.join(map(str,y)),''.join(map(str,z)),dF,dP)
        if max(vs)>-1e-12: tight+=1
print('comparable pairs',pairs,'violations',viol,'tight (difference 0 at some d)',tight)
