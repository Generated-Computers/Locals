import sys; sys.path.insert(0,'.')
from core import *
from collections import defaultdict
W=int(sys.argv[1]); maxrun=int(sys.argv[2])
def ones(y): return sum(y)
def run1(y):  # longest run of consecutive length-1 domains
    ds=domains(y)
    if not ds: return 0
    best=cur=0
    for (_,L,_) in ds+ds:
        cur = cur+1 if L==1 else 0
        best=max(best,cur)
    return min(best,len(ds))
def J1(y,Phi):
    s=sweep(y); base=Phi(s); JF=0; JP=0
    for c in range(len(y)):
        for t in 'FP':
            n=sweep(y,{c:t}); s2=sweep(n) if n is not None else None
            if s2 is None: return None
            v=Phi(s2)-base
            if t=='F': JF+=v
            else: JP+=v
    return JF,JP
confs=[]
for m in range(1<<W):
    y=[(m>>i)&1 for i in range(W)]
    if inC(y) and sweep(y) is not None and run1(y)<=maxrun: confs.append(tuple(y))
print('configurations:',len(confs))
cache={}
def get(y):
    if y not in cache: cache[y]=J1(list(y),ones)
    return cache[y]
cset=set(confs); worst=[]
for y in confs:
    a=get(y)
    if a is None: continue
    for z in raises(list(y)):
        z=tuple(z)
        if z not in cset: continue
        b=get(z)
        if b is None: continue
        dF=b[0]-a[0]; dP=b[1]-a[1]
        for d in (1/3,1/2):
            v=d*dF+(1-d)*dP
            if v>1e-12: worst.append((round(v,4),round(d,3),dF,dP,y,z))
print('violations:',len(worst))
worst.sort(reverse=True)
def show(y): return ''.join(map(str,y))
seen=set()
for v,d,dF,dP,y,z in worst:
    key=(v,d,dF,dP)
    if key in seen: continue
    seen.add(key); print(v,'d=',d,'dF',dF,'dP',dP, show(y),'->',show(z))
    if len(seen)>25: break
