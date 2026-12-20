"""(waited_miss.py) WAITING ONLY AT A MISS, ON THE REAL ENGINE. Exact generation from the SSD has to see every router's
result on the CPU. Until now that meant a wait at every layer (waited_call.py: 9.3 ms a token). Here the experts' work
is handed to the GPU BEFORE the router's result is seen, as if nothing were missing; the CPU then looks at the result
while the GPU is already computing. Only where the result names an absent expert does the CPU read it and hand the
experts' work over again (the first hand-over is thrown away). Qwen4-35B-A3B, the whole build in memory; a layer "misses"
where the recorded routing under a memory of C experts a layer missed (miss_pattern.py), and then that many real records
are read cold from a record file (layers 7 and 23 as stand-ins) before the experts' work is handed over.
  engine   as it runs in memory (control)
  wait     the CPU waits for every router's result, reads what is absent, hands the experts' work over
  spec     the experts' work handed over at once; the CPU looks at the result after; a miss reads and hands over again
usage: waited_miss.py <record file>"""
import sys, time, json, ctypes, os, fcntl
sys.path.insert(0, "/Users/you/locals/results/ssd-research")
from ra_common import guard, BUILD, OUT, np, mx
import ra_common, re, subprocess
guard("start", floor=60)
mx.set_cache_limit(256 << 20)
import locals.qwen4_fast as qf
EQ = int(os.environ.get("EXPERTS", "64"))  # experts a layer kept in memory (256: the whole build)
if EQ == 256:
    from locals.lm import load
    model, tok = load(BUILD)
else:
    # The whole build no longer loads on this Mac with memory to spare (free fell to 6%), so: the real engine, its dense
    # weights, and the first EQ experts of every layer; a router's choice e is sent to expert e * EQ // 256 (the shared
    # expert's slot to EQ). Every kernel runs at its real size on real weights; the text it writes is not the model's.
    from locals.lm import patch
    from locals.models import register
    from mlx_lm import load as mload
    from mlx.utils import tree_flatten, tree_unflatten
    register(); model, tok = mload(BUILD, lazy=True)
    model.update(tree_unflatten([(k, v[:EQ]) for k, v in tree_flatten(model.parameters()) if "switch_mlp" in k]))
    ROUTE0 = qf.route
    def route_few(logits, k, shared=False):
        inds, w, order, gate = ROUTE0(logits, k, shared); E = logits.shape[1] - 1
        return mx.where(inds >= E, EQ, inds * EQ // E).astype(mx.uint32), w, order, gate
    qf.route = route_few; patch(model)
def swap_used(): return float(re.search(r"used = ([\d.]+)M", subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout).group(1))
S_START = ra_common.SWAP0; S_LOAD = swap_used(); F_LOAD = ra_common.free_pct()
print(f"[mem] loaded: free {F_LOAD}%  swap used {S_LOAD:.0f}M (grew {S_LOAD - S_START:.0f}M while loading)", flush=True)
if F_LOAD < 10 or S_LOAD > S_START + 300: print("stopping: memory", flush=True); sys.exit(3)
def guard(tag, floor=10):
    f = ra_common.free_pct(); u = swap_used(); print(f"[mem] {tag}: free {f}%  swap used {u:.0f}M", flush=True)
    if f < floor or u > S_LOAD + 50: print("free memory under 10% or swap grew after the load: stopping", flush=True); sys.exit(3)
lm = getattr(model, "language_model", model); body = lm.model
HO = body.hand_over; ROUTE = qf.route; STREAMS = type(body).streams; INTO = qf.FusedMoe.into

REC = sys.argv[1]; idx = json.load(open(REC + ".json"))["index"]; GROUPS = {}
for key, (o, ln) in idx.items(): GROUPS.setdefault(int(ln), []).append(o)   # (the two stand-in layers' records differ in length)
GROUPS = [(ln, np.array(v, np.int64)) for ln, v in GROUPS.items()]
fd = os.open(REC, os.O_RDONLY); fcntl.fcntl(fd, 48, 1); fcntl.fcntl(fd, 45, 0)  # F_NOCACHE, F_RDAHEAD off
lib = ctypes.CDLL(OUT + "/rdrec.dylib"); lib.rr_init(); lib.read_recs.restype = ctypes.c_double
lib.read_recs.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int64), ctypes.c_int64]
rng = np.random.default_rng(1); READ = [0.0, 0]
def read(n):
    RLEN, offs = GROUPS[int(rng.integers(len(GROUPS)))]
    o = np.ascontiguousarray(rng.choice(offs, n, replace=False)); ms = lib.read_recs(n, fd, o.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), RLEN)
    assert ms >= 0; READ[0] += ms; READ[1] += n

PAT = np.load(OUT + "/miss_pattern.npz"); MISS = [None]; TOK = [0]; LAY = [0]; ON = [False]; SEEN = [0]; CUR = []; LAST = []; REDO = [0]
def missing(): return int(MISS[0][TOK[0], LAY[0]]) if ON[0] and MISS[0] is not None and LAY[0] < 40 else 0  # (a 41st call is the drafting head's)


def route_wait(logits, k, shared=False):
    out = ROUTE(logits, k, shared)
    if ON[0]:
        mx.eval(*out); SEEN[0] += int(np.array(out[0]).size); n = missing(); LAY[0] += 1
        if n: read(n)
    return out


from concurrent.futures import ThreadPoolExecutor
POOL = ThreadPoolExecutor(1); EARLY = [False]; HOLD = [False]


def route_spec(logits, k, shared=False):
    out = ROUTE(logits, k, shared); CUR[:] = [out]
    if not HOLD[0]: mx.async_eval(*out)   # (held back while a read is still under way: nothing may run before its bytes land)
    return out


def into_rec(self, x, streams, inj, n):
    LAST[:] = [self, x, streams, inj, n]; return INTO(self, x, streams, inj, n)


def streams_spec(self, inputs, cache=None):
    h = self.embed_tokens(inputs); streams = mx.concatenate([h] * self.args.hc_count, axis=-1); at = 0
    for layer, two in zip(self.layers, self.extras()):
        own = cache[at] if cache is not None else None; extra = cache[at + 1] if cache is not None and two else None
        at += 2 if two else 1; CUR.clear(); LAST.clear()
        streams = layer(streams, inputs, own, extra); mx.async_eval(streams)      # the experts' work is on the GPU already
        if ON[0] and CUR:
            SEEN[0] += int(np.array(CUR[0][0]).size); n = missing(); LAY[0] += 1    # the CPU looks at the router's result
            if n and LAST:
                read(n); streams = INTO(*LAST); mx.async_eval(streams); REDO[0] += 1  # read, and the experts' work again
    draft = getattr(self, "draft", None)
    if draft is not None and cache is not None and len(cache) >= at + draft.cache_entries:
        draft.absorb(streams, h, cache[at: at + draft.cache_entries])
    return streams


def snap(c): return None if c is None else {k: (list(v) if isinstance(v, list) else v) for k, v in c.__dict__.items()}
def restore(c, d):
    if c is not None: c.__dict__.clear(); c.__dict__.update({k: (list(v) if isinstance(v, list) else v) for k, v in d.items()})


def streams_spec2(self, inputs, cache=None):
    """One layer deeper: layer i (all of it) is handed over before the CPU looks at layer i - 1's router. A miss in
    layer i - 1 reads, hands over that layer's experts again, puts layer i's caches back and hands layer i over again."""
    h = self.embed_tokens(inputs); streams = mx.concatenate([h] * self.args.hc_count, axis=-1); at = 0; prev = None
    for i, (layer, two) in enumerate(zip(self.layers, self.extras())):
        own = cache[at] if cache is not None else None; extra = cache[at + 1] if cache is not None and two else None
        at += 2 if two else 1; saved = (snap(own), snap(extra)); CUR.clear(); LAST.clear()
        streams = layer(streams, inputs, own, extra); mx.async_eval(streams); cur = (CUR[0], list(LAST)) if ON[0] and CUR and LAST else None
        if prev is not None:
            SEEN[0] += int(np.array(prev[0][0]).size); n = missing(); LAY[0] += 1
            if n:
                fut = POOL.submit(read, n) if EARLY[0] else read(n)   # (spec3: the second hand-over is built while the read runs)
                mid = INTO(*prev[1]); restore(own, saved[0]); restore(extra, saved[1]); CUR.clear(); LAST.clear(); HOLD[0] = True
                streams = layer(mid, inputs, own, extra); HOLD[0] = False
                if EARLY[0]: fut.result()
                mx.async_eval(*CUR[0]); mx.async_eval(streams); cur = (CUR[0], list(LAST)); REDO[0] += 1
        prev = cur
    if prev is not None:
        SEEN[0] += int(np.array(prev[0][0]).size); n = missing(); LAY[0] += 1
        if n:
            fut = POOL.submit(read, n) if EARLY[0] else read(n); HOLD[0] = True; streams = INTO(*prev[1]); HOLD[0] = False
            if EARLY[0]: fut.result()
            mx.async_eval(streams); REDO[0] += 1
    draft = getattr(self, "draft", None)
    if draft is not None and cache is not None and len(cache) >= at + draft.cache_entries:
        draft.absorb(streams, h, cache[at: at + draft.cache_entries])
    return streams


def arm(name):
    qf.COMPILE = name == "engine"; qf.route = route_wait if name == "wait" else route_spec if name.startswith("spec") else ROUTE
    qf.FusedMoe.into = into_rec if name.startswith("spec") else INTO; EARLY[0] = name == "spec3"
    type(body).streams = streams_spec if name == "spec" else streams_spec2 if name in ("spec2", "spec3") else STREAMS; body.hand_over = HO


SPIN = [subprocess.Popen([sys.executable, "-c", "while True: pass"]) for _ in range(int(os.environ.get("SPIN", "0")))]  # (processes that keep CPU cores awake)
import atexit; atexit.register(lambda: [p.kill() for p in SPIN])
text = open("/Users/you/locals/README.md").read()
ids = tok.encode(text)[:400]; NT = 120; res = {}; REF = {}; ROUNDS = int(os.environ.get("ROUNDS", "3"))
for rnd in range(ROUNDS):
    for C in ("none", "102", "77", "51", "26"):
        for name in (("engine",) if C == "none" else ()) + tuple(os.environ.get("ARMS", "wait,spec,spec2").split(",")):
            arm(name); cache = lm.make_cache(); MISS[0] = None if C == "none" else PAT[C]; ON[0] = False
            for t in range(0, 36): mx.eval(lm(mx.array([[ids[t]]]), cache)[0, -1])
            ts = []; ys = []; READ[:] = [0.0, 0]; SEEN[0] = 0; REDO[0] = 0; ON[0] = True
            for j in range(NT):
                TOK[0] = j; LAY[0] = 0; t0 = time.perf_counter(); y = mx.argmax(lm(mx.array([[ids[36 + j]]]), cache)[0, -1]); mx.eval(y); ts.append((time.perf_counter() - t0) * 1e3); ys.append(int(y))
                assert name == "engine" or LAY[0] in (40, 41), LAY[0]
            ON[0] = False; ts = np.array(ts)
            r = dict(median=float(np.median(ts)), mean=float(ts.mean()), p90=float(np.percentile(ts, 90)), reads=READ[1] / NT, read_ms=READ[0] / NT, seen=SEEN[0], redo=REDO[0] / NT)
            REF.setdefault("ys", ys); r["same_tokens"] = int(sum(u == v for u, v in zip(ys, REF["ys"])))
            res.setdefault(f"{C}/{name}", []).append(r)
            print(f"round {rnd} memory {C:>4s} {name:6s}: mean {ts.mean():6.2f} ms a token (median {np.median(ts):.2f}, p90 {np.percentile(ts, 90):.2f}); {r['reads']:.1f} reads a token taking {r['read_ms']:.2f} ms; layers handed over twice {r['redo']:.1f}; numbers seen {SEEN[0]}; tokens equal to the engine's {r['same_tokens']} of {NT}", flush=True)
            del cache; mx.clear_cache(); guard(name); json.dump(res, open(OUT + "/" + os.environ.get("TAG", "waited_miss") + ".json", "w"), indent=1)
arm("engine"); print("done", flush=True)
