"""(split_bench.py) COMPUTING A CELL'S PRESENT EXPERTS WHILE ITS ABSENT ONES ARE READ: what it saves, measured with the
engine's own expert kernels (locals.moe experts_up / experts_down) on made-up weights of Qwen4's sizes (hidden 2048,
512 units an expert, 3-bit gate and up, 4-bit down; E experts of one layer, no model loaded) and real cold reads of
expert records from the SSD (rdrec.c, a record file of mkrec.py).

A cell with n absent experts of its 8:
  wait   : read the n records, then one GPU call computes all 8 experts and adds them to the stream
  overlap: start the read; a GPU call computes the 8 - n present experts meanwhile; when the read is done a second
           GPU call computes the n and adds all 8 in their order (the same sum: each expert's output is one kernel's
           either way, so the stream gets the same bits)
Timed from the router's result (on the CPU) to the stream evaluated. Also: the GPU calls alone."""
import ctypes, fcntl, json, os, sys, time
import numpy as np
import mlx.core as mx, mlx.nn as nn
from mlx_lm.models.switch_layers import QuantizedSwitchLinear
from locals.moe import experts_up, experts_down

OUT = "/Users/you/locals/results/ssd-research"; REC = sys.argv[1]
E, D, I, K = int(os.environ.get("E", "96")), 2048, 512, 8
N = int(os.environ.get("N", "300"))
rng = np.random.default_rng(0)


def q(rows, cols, bits):
    m = QuantizedSwitchLinear.__new__(QuantizedSwitchLinear); nn.Module.__init__(m)
    m.group_size, m.bits, m.mode = 64, bits, "affine"
    m.weight = mx.array(rng.integers(0, 2 ** 32, (E, rows, cols * bits // 32), dtype=np.uint32))
    m.scales = mx.array((rng.standard_normal((E, rows, cols // 64)) * 0.002).astype(np.float32)).astype(mx.bfloat16)
    m.biases = mx.array((rng.standard_normal((E, rows, cols // 64)) * 0.01).astype(np.float32)).astype(mx.bfloat16)
    m.global_scale = None; m.freeze(); mx.eval(m.parameters()); return m


GU, DN = q(2 * I, D, 3), q(D, I, 4)
print(f"made-up experts: {E} x {(GU.weight.nbytes + GU.scales.nbytes + GU.biases.nbytes + DN.weight.nbytes + DN.scales.nbytes + DN.biases.nbytes) / E / 1e6:.2f} MB", flush=True)


def slots(x, inds):
    """Each expert's output for the row x (1, D): (len(inds), D), the engine's kernels."""
    ii = mx.array(np.asarray(inds, np.uint32)[None]); order = mx.arange(len(inds), dtype=mx.uint32)
    return experts_down(experts_up(x, ii, GU, order), ii, None, DN, order=order, raw=True)


def add(x, ys, w):
    return (x.astype(mx.float32) + (ys.astype(mx.float32) * w[:, None]).sum(axis=0, keepdims=True) * 0.01).astype(x.dtype)


RD = ctypes.CDLL(OUT + "/rdrec.dylib"); RD.read_recs.restype = ctypes.c_double
RD.read_recs.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int64]; assert RD.rr_init() == 0
idx = json.load(open(REC + ".json")); L0 = idx["layers"][0]; pos0, rec = idx["index"][f"{L0}/0"]
fd = os.open(REC, os.O_RDONLY); fcntl.fcntl(fd, 48, 1); fcntl.fcntl(fd, 45, 0)
from concurrent.futures import ThreadPoolExecutor
CH = ThreadPoolExecutor(1)


def read(n):
    ex = rng.choice(256, n, replace=False); offs = (ctypes.c_int64 * n)(*[pos0 + int(e) * rec for e in ex])
    ms = RD.read_recs(n, fd, offs, rec); assert ms >= 0; return ms


W = mx.array(np.full(K, 1 / K, np.float32)); x0 = mx.array(rng.standard_normal((1, D)).astype(np.float32)).astype(mx.bfloat16); mx.eval(W, x0)
med = lambda v: float(np.median(v))
for _ in range(30): mx.eval(add(x0, slots(x0, rng.choice(E, K, replace=False)), W))

# 1. the GPU calls alone: a cell's k experts and the add, one call a cell; and 40 cells in one call
res = dict(gpu={}, cells={})
x = x0
for k in range(1, K + 1):
    ts = []
    for _ in range(N):
        inds = rng.choice(E, k, replace=False); t = time.perf_counter(); x = add(x, slots(x, inds), W[:k]); mx.eval(x); ts.append((time.perf_counter() - t) * 1e3)
    res["gpu"][k] = med(ts)
ts = {k: [] for k in (1, 4, 8)}
for _ in range(20):
    for k in ts:
        y = x0; t = time.perf_counter()
        for _ in range(40): y = add(y, slots(y, rng.choice(E, k, replace=False)), W[:k])
        mx.eval(y); ts[k].append((time.perf_counter() - t) * 1e3 / 40)
res["chain"] = {k: med(v) for k, v in ts.items()}
ts = []
for _ in range(N):   # the split alone, no read: present 4 in one call, the other 4 and the add in a second
    inds = rng.choice(E, K, replace=False); t = time.perf_counter(); a = slots(x, inds[:4]); mx.eval(a); x = add(x, mx.concatenate([a, slots(x, inds[4:])]), W); mx.eval(x); ts.append((time.perf_counter() - t) * 1e3)
res["split_4_4_no_read"] = med(ts)
print("GPU alone, ms a cell (one call a cell) by experts computed:", {k: round(v, 3) for k, v in res["gpu"].items()}, "| 40 cells in one call:", {k: round(v, 3) for k, v in res["chain"].items()},
      "| 4 + 4 in two calls:", round(res["split_4_4_no_read"], 3), flush=True)

# 2. cells that read: wait against overlap, interleaved, the same numbers of absent experts
for n in (1, 2, 3, 4, 6, 8):
    tw, to, rw, ro, g1 = [], [], [], [], []
    for it in range(N):
        inds = rng.choice(E, K, replace=False); time.sleep(0.0005)
        t = time.perf_counter(); r = read(n); x = add(x, slots(x, inds), W); mx.eval(x); tw.append((time.perf_counter() - t) * 1e3); rw.append(r)
        time.sleep(0.0005)
        t = time.perf_counter(); f = CH.submit(read, n)
        if n < K:
            a = slots(x, inds[: K - n]); mx.eval(a); g1.append((time.perf_counter() - t) * 1e3)
        r = f.result(); b = slots(x, inds[K - n:]); x = add(x, mx.concatenate([a, b]) if n < K else b, W); mx.eval(x)
        to.append((time.perf_counter() - t) * 1e3); ro.append(r)
    res["cells"][n] = dict(wait=med(tw), overlap=med(to), read_wait=med(rw), read_overlap=med(ro), present_call=med(g1) if g1 else 0.0, wait_mean=float(np.mean(tw)), overlap_mean=float(np.mean(to)))
    c = res["cells"][n]
    print(f"{n} absent: wait {c['wait']:.3f} ms (read {c['read_wait']:.3f}) | overlap {c['overlap']:.3f} ms (read {c['read_overlap']:.3f}, the present experts' call done at {c['present_call']:.3f}) | saved {c['wait'] - c['overlap']:.3f} ms", flush=True)
json.dump(res, open(OUT + "/split_bench.json", "w"), indent=1)
