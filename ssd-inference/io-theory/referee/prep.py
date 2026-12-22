"""Referee: extract the 8 chosen experts per (token, layer) from the trace; count ties."""
import numpy as np, os
D = '/Users/you/locals/results/ssd-research'
OUT = os.path.join(D, 'io-theory', 'referee', 'choices.npz')
z = np.load(os.path.join(D, 'trace.npz'))
names = [k[:-7] for k in z.files if k.endswith('/logits')]
res = {}
for nm in names:
    lg = z[nm + '/logits']                      # (T, 40, 256) float16
    T = lg.shape[0]
    srt = np.argsort(-lg.astype(np.float32), axis=-1, kind='stable')
    top = np.sort(srt[..., :8], axis=-1).astype(np.uint8)
    v = np.take_along_axis(lg, srt[..., :9], axis=-1)
    ties = int((v[..., 7] == v[..., 8]).sum())
    nan = int(np.isnan(lg.astype(np.float32)).sum())
    print(nm, T, 'ties at 8/9 boundary:', ties, 'nan:', nan, 'of cells', T * 40)
    res[nm] = top
np.savez(OUT, **res)
