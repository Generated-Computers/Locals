"""Time bytes from a cold file to an evaluated MLX array (unified memory: the Metal buffer is the GPU-visible copy)."""
import json, os, struct, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import mlx.core as mx

D = os.path.expanduser("~/models/Qwen4-35B-A3B-MLX-mixed-3-4bit")
EVICT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "evict")
shards = [f"{D}/model-000{n}-of-00033.safetensors" for n in (14, 15, 16, 17, 18, 22, 23, 24)]

def evict(p): subprocess.run([EVICT, p], stdout=subprocess.DEVNULL)

def header(p):
    with open(p, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
    h.pop("__metadata__", None)
    return 8 + n, h

NP = {"F16": np.float16, "BF16": np.uint16, "F32": np.float32, "U32": np.uint32, "U8": np.uint8, "I8": np.int8, "I32": np.int32, "U16": np.uint16, "I64": np.int64}

def t_mxload(p):
    t0 = time.perf_counter(); d = mx.load(p); t1 = time.perf_counter()
    mx.eval(*d.values()); t2 = time.perf_counter()
    n = sum(v.nbytes for v in d.values())
    return n, t1 - t0, t2 - t1

def t_pread(p, threads, nocache):
    base, h = header(p)
    fd = os.open(p, os.O_RDONLY)
    if nocache:
        import fcntl; fcntl.fcntl(fd, 48, 1)  # F_NOCACHE
    items = [(k, v) for k, v in h.items()]
    bufs = {}
    t0 = time.perf_counter()
    def rd(kv):
        k, v = kv; a, b = v["data_offsets"]
        buf = np.empty(b - a, dtype=np.uint8)
        got = os.preadv(fd, [memoryview(buf)], base + a)
        assert got == b - a, (got, b - a)
        return k, buf
    with ThreadPoolExecutor(threads) as ex:
        for k, buf in ex.map(rd, items): bufs[k] = buf
    t1 = time.perf_counter()
    arrs = []
    for k, v in items:
        a = bufs[k].view(NP[v["dtype"]]).reshape(v["shape"])
        arrs.append(mx.array(a))
    mx.eval(*arrs)
    t2 = time.perf_counter()
    os.close(fd)
    return sum(b.nbytes for b in bufs.values()), t1 - t0, t2 - t1

def t_memmap(p):
    base, h = header(p)
    mm = np.memmap(p, dtype=np.uint8, mode="r")
    t0 = time.perf_counter(); arrs = []; n = 0
    for k, v in h.items():
        a, b = v["data_offsets"]; n += b - a
        arrs.append(mx.array(mm[base + a: base + b].view(NP[v["dtype"]]).reshape(v["shape"])))
    mx.eval(*arrs); t1 = time.perf_counter()
    return n, 0.0, t1 - t0

def show(tag, r):
    n, a, b = r
    print(f"{tag:46s} {n/1e6:8.1f} MB  step1 {a*1e3:8.1f} ms  step2 {b*1e3:8.1f} ms  total {n/(a+b)/1e9:6.2f} GB/s", flush=True)

print("mlx", mx.__version__, "tensors in shard:", len(header(shards[0])[1]))
for p in shards: evict(p)
show("mx.load + eval, cold", t_mxload(shards[0]))
show("mx.load + eval, warm (page cache)", t_mxload(shards[0]))
show("mx.load + eval, cold (2nd shard)", t_mxload(shards[1]))
for th in (1, 4, 8, 16):
    evict(shards[2]); show(f"preadv x{th} F_NOCACHE -> np -> mx.array, cold", t_pread(shards[2], th, True))
evict(shards[3]); show("preadv x8 buffered -> np -> mx.array, cold", t_pread(shards[3], 8, False))
show("preadv x8 buffered -> np -> mx.array, warm", t_pread(shards[3], 8, False))
evict(shards[4]); show("np.memmap -> mx.array, cold", t_memmap(shards[4]))
show("np.memmap -> mx.array, warm", t_memmap(shards[4]))
# pure copy cost numpy -> MLX
a = np.ones(1 << 29, dtype=np.uint8); t0 = time.perf_counter(); x = mx.array(a); mx.eval(x); t = time.perf_counter() - t0
print(f"numpy -> mx.array copy of 512 MiB: {a.nbytes/t/1e9:.2f} GB/s")
# is the array usable by the GPU right away: one reduction on it
t0 = time.perf_counter(); s = mx.sum(x.astype(mx.uint32)); mx.eval(s); print(f"first GPU op on it: {(time.perf_counter()-t0)*1e3:.1f} ms")
for p in shards: evict(p)
