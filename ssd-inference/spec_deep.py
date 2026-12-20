"""(spec_deep.py) EXACT generation with a guess of the requests SEVERAL LAYERS AHEAD. No training, no loss.

While the exact pass waits for a layer's absent experts the GPU is idle. It then runs the following layers ahead on the
stream as it is (absent experts left out, in the layer waited for and in the layers run ahead), up to DEPTH layers, one
layer step of GPU time each, as far as the wait lasts. Each router met names experts; those not in memory are prefetched
as one read. When the exact pass reaches a layer it waits only for what is still missing. Wrong guesses are wasted reads.

Pass A: the exact model, to record the true requests (they fix what is in memory: LRU, CAP experts per layer).
Pass B: the exact model again with the run-ahead; recall of the guesses by depth, and a token's time on the law
a + b n ms for n experts read together, one channel, layer step TAU (section 16.6).
"""
import os, subprocess, sys, time, json, re, glob, struct
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np
import mlx.core as mx
from mlx.utils import tree_flatten, tree_unflatten

sys.path.insert(0, "/Users/you/locals")
OUT = "/Users/you/locals/results/ssd-research"
sys.path.insert(0, OUT)
from ra_policy import LayerMemory, INF
BUILD = os.path.expanduser("~/models/Qwen4-35B-A3B-MLX-mixed-3-4bit")
K, E = 8, 256
T = int(os.environ.get("T", "512")); CAP = int(os.environ.get("CAP", "26"))
TAU = 0.325; ISSUE = 0.5          # ms a layer; the router fires this far into its layer
NTEXT = int(os.environ.get("NTEXT", "0"))


def free_pct() -> int:
    out = subprocess.run(["memory_pressure"], capture_output=True, text=True).stdout
    return int(re.search(r"free percentage: (\d+)%", out).group(1))


SWAP0 = None


def guard(tag):
    global SWAP0
    f = free_pct()
    swap = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout.strip()
    used = float(re.search(r"used = ([\d.]+)M", swap).group(1))
    SWAP0 = used if SWAP0 is None else SWAP0
    print(f"[mem] {tag}: free {f}%  swap used {used:.0f}M  mlx active {mx.get_active_memory()/1e9:.2f} GB peak {mx.get_peak_memory()/1e9:.2f}", flush=True)
    if f < 15 or used > SWAP0 + 300:
        print("free memory under 15% or swap grew: stopping", flush=True)
        sys.exit(3)


def evict(paths):
    for p in paths:
        subprocess.run([OUT + "/evict", p], stdout=subprocess.DEVNULL)


guard("start")
mx.set_wired_limit(mx.device_info()["max_recommended_working_set_size"])
mx.set_cache_limit(256 << 20)

from locals.models import register
register()
from mlx_lm import load

t0 = time.time()
model, tok = load(BUILD, lazy=True)
dense = [v for k, v in tree_flatten(model.parameters()) if "switch_mlp" not in k]
mx.eval(dense)
shards = sorted(glob.glob(BUILD + "/model-0*.safetensors"))
evict(shards)
print(f"dense weights resident in {time.time()-t0:.1f}s", flush=True)
guard("dense loaded")

where = {}
for p in shards:
    with open(p, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]; h = json.loads(f.read(n))
    for k in h:
        m = re.match(r"model\.language_model\.layers\.(\d+)\.mlp\.switch_mlp\.(.+)", k)
        if m:
            where.setdefault(int(m.group(1)), {})[m.group(2)] = (p, k)

from locals.models import qwen4_moe

body = model.language_model.model
layers = body.layers
NL = len(layers)
NHC = body.args.hc_count
CUR = {}

from collections import OrderedDict
import mlx.nn as nn
T = int(os.environ.get("T", "512")); CAP = int(os.environ.get("CAP", "26")); NTEXT = int(os.environ.get("NTEXT", "0"))
A, Bm = float(os.environ.get("A", "0.27")), float(os.environ.get("B", "0.32")); TAU = 0.325; ISSUE = 0.5
WIDES = [int(v) for v in os.environ.get("WIDE", "8,10,12").split(",")]
def read(path, n=40000):
    with open(path, "r", errors="replace") as f:
        return f.read(n)
import textwrap, heapq, argparse, json as _j, collections, shlex, statistics, difflib, glob as _g
man = subprocess.run("man tar | col -b", shell=True, capture_output=True, text=True).stdout
answers = json.load(open(OUT + "/chat_texts.json"))
def chat(q, a):
    try: p = tok.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True, tokenize=False, enable_thinking=False)
    except TypeError: p = tok.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True, tokenize=False)
    return p + a
texts = {"python_stdlib": read(textwrap.__file__), "man_tar": man, "markdown_readme": read("/Users/you/locals/README.md"),
         "chat_code": chat(*answers["chat_code"]), "chat_explain": chat(*answers["chat_explain"]), "chat_russian": chat(*answers["chat_russian"])}
for m in (heapq, argparse, _j.decoder, collections, shlex, statistics, difflib):
    texts["py_" + m.__name__] = read(m.__file__)[3000:]
for c in ("ls", "find", "ssh", "curl", "awk"):
    t = subprocess.run(f"man {c} | col -b", shell=True, capture_output=True, text=True).stdout
    if len(t) > 6000: texts["man_" + c] = t[1500:]
for p in sorted(_g.glob("/Users/you/locals/docs/*/README.md"))[:3]:
    texts["doc_" + p.split("/")[-2]] = read(p)
ids = {n: tok.encode(t)[:T] for n, t in texts.items()}

ids = {n: tok.encode(t)[:T] for n, t in texts.items()}
if NTEXT: ids = dict(list(ids.items())[:NTEXT])
Ttot = sum(len(v) for v in ids.values()); print(f"{len(ids)} texts, {Ttot} tokens", flush=True)

RMAX = int(os.environ.get("DEPTH", "4"))
MODE = {"spec": 0}; GUESS = {}; PART = {}; TOPS = {}; PRES = {}
VAR = ["wait"] + [f"depth{d}" for d in range(1, RMAX + 1)]
MEM = {}; TLv = {}; CHv = {}; ISS = {}
ST = {v: dict(reads=0, waited=0, wasted=0, time=0.0) for v in VAR}
REC = {d: [0, 0.0] for d in range(1, RMAX + 1)}
PASS = {"a": True}


def feed(self, streams):
    mlp = self.mlp; i = CUR["layer"]; n = CUR["text"]
    x, weights = self.mlp_hyper_connection(streams)
    gates = mx.softmax(mlp.gate(x).astype(mx.float32), axis=-1, precise=True)
    g = np.array(gates[0]).astype(np.float64)
    top = np.argsort(-g, axis=1)[:, :K]; w = np.take_along_axis(g, top, 1); w = w / w.sum(1, keepdims=True); Tn = g.shape[0]
    sh = mx.sigmoid(mlp.shared_expert_gate(x)) * mlp.shared_expert(x)
    if MODE["spec"]:                                    # a layer run ahead: its router's choice is the guess; only experts in memory are applied
        d = MODE["spec"]; GUESS[(d, i, n)] = top.copy()
        if d == RMAX: return streams
        pres = np.take_along_axis(PRES[(n, i)], top, 1)
        ys = mlp.switch_mlp(x, mx.array(top[None].astype(np.int32)))
        y = (ys * mx.array((w * pres)[None].astype(np.float32)).astype(x.dtype)[..., None]).sum(axis=-2) + sh
        return self.mlp_hyper_connection.put(streams, y, weights)
    if PASS["a"]:
        TOPS[(n, i)] = top.copy()
        ys = mlp.switch_mlp(x, mx.array(top[None].astype(np.int32)))
        return self.mlp_hyper_connection.put(streams, (ys * mx.array(w[None].astype(np.float32)).astype(x.dtype)[..., None]).sum(axis=-2) + sh, weights)
    for d in range(1, RMAX + 1):
        gs = GUESS.get((d, i, n))
        if gs is not None: REC[d][0] += Tn * K; REC[d][1] += float((top[:, :, None] == gs[:, None, :]).any(-1).sum())
    for v in VAR:
        key = (v, n); mem = MEM.setdefault((key, i), OrderedDict()); tl = TLv.setdefault(key, np.zeros(Tn)); ch = CHv.setdefault(key, np.zeros(Tn))
        iss = ISS.setdefault(key, np.full((NL + RMAX + 1, RMAX + 1, Tn), np.inf)); st = ST[v]; depth = int(v[5:]) if v != "wait" else 0
        if i == 0: tl[:] = 0.0; ch[:] = 0.0
        for t in range(Tn):
            tr = top[t].tolist(); r = tl[t] + ISSUE * TAU; arr = {}
            for d in range(depth, 0, -1):                 # prefetches aimed at this layer, the earliest issued first
                if iss[i, d, t] < np.inf:
                    want = [e for e in GUESS[(d, i, n)][t].tolist() if e not in mem and e not in arr]
                    if want:
                        done = max(ch[t], iss[i, d, t]) + A + Bm * len(want); ch[t] = done
                        for e in want: arr[e] = done
                        st["reads"] += len(want)
            for e in arr: mem[e] = 1
            need = [e for e in tr if e not in mem]
            st["wasted"] += len([e for e in arr if e not in tr])
            moe = max([r] + [arr[e] for e in tr if e in arr])
            if need:
                moe = max(moe, max(ch[t], r) + A + Bm * len(need)); ch[t] = max(ch[t], r) + A + Bm * len(need)
                for e in need: mem[e] = 1
            for e in tr: mem.move_to_end(e)
            st["reads"] += len(need); st["waited"] += len(need)
            for d in range(1, depth + 1):                 # the wait [r, moe) is GPU time for running ahead: one layer step a layer
                if r + d * TAU <= moe and i + d < NL: iss[i + d, d, t] = r + d * TAU
            while len(mem) > CAP:
                for e in mem:
                    if e not in tr:
                        del mem[e]; break
                else: break
            tl[t] = moe + (1 - ISSUE) * TAU
            if i == NL - 1: st["time"] += tl[t]
    pres = np.take_along_axis(PRES[(n, i)], top, 1)
    ys = mlp.switch_mlp(x, mx.array(top[None].astype(np.int32))); mx.eval(ys)
    y = (ys * mx.array(w[None].astype(np.float32)).astype(x.dtype)[..., None]).sum(axis=-2) + sh
    yp = (ys * mx.array((w * pres)[None].astype(np.float32)).astype(x.dtype)[..., None]).sum(axis=-2) + sh
    PART[n] = self.mlp_hyper_connection.put(streams, yp, weights); mx.eval(PART[n])
    return self.mlp_hyper_connection.put(streams, y, weights)


qwen4_moe.DecoderLayer.feed = feed
extras = body.extras(); ats = []; at = 0
for two in extras: ats.append(at); at += 2 if two else 1
LOADED = set()


def load_layer(j):
    if j in LOADED or j >= NL: return
    lazy = {}
    for p in {p for p, k in where[j].values()}: lazy.update(mx.load(p))
    layers[j].mlp.switch_mlp.update(tree_unflatten([(name, lazy[k]) for name, (p, k) in where[j].items()])); LOADED.add(j)


def unload_layer(j):
    files = {p for p, k in where[j].values()}; lazy = {}
    for p in files: lazy.update(mx.load(p))
    layers[j].mlp.switch_mlp.update(tree_unflatten([(name, lazy[k]) for name, (p, k) in where[j].items()])); LOADED.discard(j)
    del lazy; mx.clear_cache(); evict(files)


def run(spec):
    streams = {}
    for n in ids:
        h = body.embed_tokens(mx.array([ids[n]])); st = mx.concatenate([h] * NHC, axis=-1); mx.eval(st); streams[n] = st
    caches = {n: model.make_cache() for n in ids}; t00 = time.time()
    for i in range(NL):
        for j in range(i, min(i + (RMAX if spec else 1), NL)): load_layer(j)
        for n in ids:
            CUR["layer"] = i; CUR["text"] = n; cache = caches[n]; tk = mx.array([ids[n]])
            out = layers[i](streams[n], tk, cache[ats[i]], cache[ats[i] + 1] if extras[i] else None); mx.eval(out); streams[n] = out
            cache[ats[i]] = None
            if extras[i]: cache[ats[i] + 1] = None
            if spec:
                st = PART.pop(n); tmp = model.make_cache()
                for d in range(1, RMAX + 1):
                    j = i + d
                    if j >= NL: break
                    MODE["spec"] = d; CUR["layer"] = j
                    st = layers[j](st, tk, tmp[ats[j]], tmp[ats[j] + 1] if extras[j] else None); mx.eval(st)
                MODE["spec"] = 0; del tmp, st
        for k in [k for k in GUESS if k[1] <= i]: del GUESS[k]
        unload_layer(i)
        if i % 13 == 0 or i == NL - 1: guard(f"layer {i} ({time.time()-t00:.0f}s)")


run(False)                                               # pass A: the true requests
for n in ids:                                            # what LRU holds before each cell
    Tn = len(ids[n])
    for i in range(NL):
        P = np.zeros((Tn, E), bool); mem = OrderedDict(); top = TOPS[(n, i)]
        for t in range(Tn):
            if mem: P[t, list(mem.keys())] = True
            tr = top[t].tolist()
            for e in tr: mem[e] = 1; mem.move_to_end(e)
            while len(mem) > CAP: mem.popitem(last=False)
        PRES[(n, i)] = P
PASS["a"] = False
print("pass A done", flush=True)
run(True)
res = dict(cap=CAP, a=A, b=Bm, recall={d: REC[d][1] / max(REC[d][0], 1) for d in REC})
print("share of a layer's true 8 experts named by the guess made d layers before: " + ", ".join(f"d={d}: {100*res['recall'][d]:.1f}%" for d in REC), flush=True)
for v in VAR:
    st = ST[v]; ms = st["time"] / Ttot; res[v] = dict(reads=st["reads"] / Ttot, waited=st["waited"] / Ttot, wasted=st["wasted"] / Ttot, ms=ms)
    print(f"   {v:7s}: reads {st['reads']/Ttot:6.1f} a token ({st['waited']/Ttot:5.1f} waited for, {st['wasted']/Ttot:5.1f} wasted) | {ms:.1f} ms | {1000/ms:.1f} tokens/s", flush=True)
json.dump(res, open(OUT + f"/spec_deep_cap{CAP}.json", "w"), indent=1)
guard("end")
