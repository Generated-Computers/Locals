from walls import step
W=48
def cfg(a,g):
    return {c:(1 if (c-1)%(a+g)<a else 0) for c in range(W)}
def run(old,noise,rows):
    out=[old]; cur=old
    for r in range(rows):
        cur=step(cur, noise if r==0 else {}, None); out.append(cur)
    return out
old=cfg(5,3)
for c0 in range(16,24):
    for kind in 'FP':
        rows=run(old,{c0:kind},4)
        ms=[sum(r[c] for c in range(8,40)) for r in rows]
        print(c0%8,kind,[m-ms[0] for m in ms], ''.join(str(rows[-1][c]) for c in range(8,40)))
print('noiseless', ''.join(str(run(old,{},4)[-1][c]) for c in range(8,40)))
