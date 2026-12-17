# First-order LP for a pair functional Psi = M + sum_p w_p * count_p  (patterns of width K over {A0,A1,D}).
# Configurations: pairs Ym <= Yp of clean (MIS) ring configurations of width W.
import sys, itertools, pickle, os; sys.path.insert(0,'.')
from core import *
from lp import solve
W=int(sys.argv[1]); K=int(sys.argv[2]); dsel=[float(eval(v)) for v in sys.argv[3].split(',')]; cmin=float(sys.argv[4])
def mis_confs(W):
    out=[]
    for m in range(1<<W):
        y=[(m>>i)&1 for i in range(W)]
        if inC(y) and all(L>=3 for (_,L,_) in domains(y)): out.append(tuple(y))
    return out
fn='pairs_%d.pkl'%W
if os.path.exists(fn): confs,pairs=pickle.load(open(fn,'rb'))
else:
    confs=mis_confs(W)
    pairs=[(ym,yp) for ym in confs for yp in confs if all(a<=b for a,b in zip(ym,yp))]
    pickle.dump((confs,pairs),open(fn,'wb'))
print('clean configurations',len(confs),'pairs',len(pairs))
pats=[p for p in itertools.product(range(3),repeat=K) if 2 in p]; PI={p:i for i,p in enumerate(pats)}; NP=len(pats)
def sym(ym,yp): return tuple(2 if (a==0 and b==1) else a for a,b in zip(ym,yp))
def counts(s):
    v=[0]*NP
    for c in range(W):
        p=tuple(s[(c+i)%W] for i in range(K))
        if p in PI: v[PI[p]]+=1
    return v
# one-step images (first order): for each copy, cell, type -> healed configuration
img={}
def image(y,c,t):
    key=(y,c,t)
    if key not in img: img[key]=tuple(sweep(sweep(list(y),{c:t})))
    return img[key]
rows=[]
for (ym,yp) in pairs:
    s0=sym(ym,yp); M0=s0.count(2); c0=counts(s0)
    drift={}
    for t in 'FP':
        dM=0; dc=[0]*NP
        for c in range(W):
            s1=sym(image(ym,c,t),image(yp,c,t)); dM+=s1.count(2)-M0; c1=counts(s1)
            for i in range(NP): dc[i]+=c1[i]-c0[i]
        drift[t]=(dM,dc)
    rows.append((M0,c0,drift))
print('drifts computed')
# variables: w (NP), slack s; minimise s subject to first-order drift <= s for every pair (with M>0), Psi >= cmin*M
A=[]; b=[]
for (M0,c0,dr) in rows:
    if M0==0: continue
    for d in dsel:
        cst=d*dr['F'][0]+(1-d)*dr['P'][0]
        row=[d*dr['F'][1][i]+(1-d)*dr['P'][1][i] for i in range(NP)]
        A.append(row+[-1.0]); b.append(-cst)
    # Psi >= cmin*M  <=>  -(sum w c0) <= M0 - cmin*M0
    A.append([-c0[i] for i in range(NP)]+[0.0]); b.append((1-cmin)*M0)
for i in range(NP):
    r=[0.0]*(NP+1); r[i]=1; A.append(r); b.append(6.0)
    r=[0.0]*(NP+1); r[i]=-1; A.append(r); b.append(6.0)
print('LP rows',len(A),'vars',NP+1)
x=solve(A,b,[0.0]*NP+[-1.0])
if x is None: print('LP failed'); sys.exit()
print('least worst first-order drift:',round(x[NP],5))
big=sorted([(abs(x[i]),pats[i],round(x[i],3)) for i in range(NP)],reverse=True)[:12]
for a,p,v in big: print(''.join('abD'[q] for q in p),v)
# report the worst pairs at the optimum
res=[]
j=0
for (ym,yp),(M0,c0,dr) in zip(pairs,rows):
    if M0==0: continue
    for d in dsel:
        cst=d*dr['F'][0]+(1-d)*dr['P'][0]
        v=cst+sum((d*dr['F'][1][i]+(1-d)*dr['P'][1][i])*x[i] for i in range(NP))
        res.append((v,d,ym,yp,cst))
res.sort(key=lambda t:-t[0])
for v,d,ym,yp,cst in res[:10]:
    print(round(v,4),'d=%.3f'%d,'M-drift %.3f'%cst,''.join('abD'[q] for q in sym(ym,yp)))
