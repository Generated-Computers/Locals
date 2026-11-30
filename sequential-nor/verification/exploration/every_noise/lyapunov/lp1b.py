import sys; sys.path.insert(0,'.')
exec(open('lp1.py').read().split("A=[]; b=[]")[0])
dsel=[float(eval(v)) for v in sys.argv[2].split(',')]
A=[]; b=[]; tags=[]
for y in confs:
    for z in confs:
        if y==z or any(p>q for p,q in zip(y,z)): continue
        for d in dsel:
            row=[0.0]*NV; cst=0.0
            for (wt,idx) in ((d,0),(1-d,1)):
                cz,fz=J[z][idx]; cy,fy=J[y][idx]; cst+=wt*(cz-cy)
                for k in range(NV): row[k]+=wt*(fz[k]-fy[k])
            A.append(row+[-1.0]); b.append(-cst); tags.append((y,z,d))
for k in range(NV):
    r=[0.0]*(NV+1); r[k]=1; A.append(r); b.append(10.0)
    r=[0.0]*(NV+1); r[k]=-1; A.append(r); b.append(10.0)
x=solve(A,b,[0.0]*NV+[-1.0])
print('d in',dsel,'weights',[round(v,4) for v in x[:NV]],'smallest possible max violation',round(x[NV],5))
viol=[(sum(A[i][k]*x[k] for k in range(NV))-b[i],tags[i]) for i in range(len(tags))]
viol.sort(key=lambda t:-t[0])
for v,(y,z,d) in viol[:6]: print(round(v,4),''.join(map(str,y)),'->',''.join(map(str,z)),'d=%.3f'%d)
