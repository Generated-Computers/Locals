"""(idle_bench.py) WHAT A GPU CALL COSTS AFTER THE GPU STOOD IDLE (as it does while a cell waits for a read), and whether keeping it busy removes that. Set-up as split_bench.py:
(split_bench.py) COMPUTING A CELL'S PRESENT EXPERTS WHILE ITS ABSENT ONES ARE READ: what it saves, measured with the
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


res = {}
def cell(k=K):
    global x
    inds = rng.choice(E, k, replace=False); t = time.perf_counter(); x = add(x, slots(x, inds), W[:k]); mx.eval(x); return (time.perf_counter() - t) * 1e3
x = x0
def spin(ms):
    t = time.perf_counter()
    while (time.perf_counter() - t) * 1e3 < ms: pass
def warm(ms):
    t = time.perf_counter()
    while (time.perf_counter() - t) * 1e3 < ms: mx.eval(x0 + 1)
tiny = []
for _ in range(300): t = time.perf_counter(); mx.eval(x0 + 1); tiny.append((time.perf_counter() - t) * 1e3)
print(f"a tiny GPU call: {med(tiny):.3f} ms", flush=True)
# 1. no SSD: the call after an idle gap; the CPU sleeps, the CPU spins, or the GPU is kept busy with tiny calls
for gap in (0.0, 0.3, 0.6, 1.0, 2.0, 3.0, 10.0):
    r = {}
    for name, fn in (("sleep", lambda g: time.sleep(g / 1e3)), ("spin", spin), ("gpu busy", warm)):
        ts = []
        for _ in range(N):
            if gap: fn(gap)
            ts.append(cell())
        r[name] = med(ts)
    res[f"gap {gap}"] = r
    print(f"idle {gap:4.1f} ms, then a cell's call (8 experts): CPU asleep {r['sleep']:.3f} | CPU spinning {r['spin']:.3f} | GPU kept busy {r['gpu busy']:.3f} ms", flush=True)
# 2. with the read: the cell's time after the read's last byte, the caller asleep on the read / spinning / keeping the GPU busy
for n in (1, 2, 4, 8):
    r = {}
    for name in ("sleep", "spin", "gpu busy"):
        ts, rd = [], []
        for _ in range(N):
            time.sleep(0.0005); t = time.perf_counter(); f = CH.submit(read, n)
            if name == "spin":
                while not f.done(): pass
            elif name == "gpu busy":
                while not f.done(): mx.eval(x0 + 1)
            ms = f.result(); cell(); ts.append((time.perf_counter() - t) * 1e3); rd.append(ms)
        r[name] = (med(ts), med(rd))
    res[f"read {n}"] = r
    print(f"{n} absent, the cell from request to stream: asleep {r['sleep'][0]:.3f} (read {r['sleep'][1]:.3f}) | spinning {r['spin'][0]:.3f} (read {r['spin'][1]:.3f}) | GPU kept busy {r['gpu busy'][0]:.3f} (read {r['gpu busy'][1]:.3f}) ms", flush=True)
json.dump(res, open(OUT + "/idle_bench.json", "w"), indent=1)
