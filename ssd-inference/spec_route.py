"""(spec_route.py) EXACT generation, reads overlapped with the computation by SPECULATIVE ROUTING. No training, no loss:
the output is the exact model's whatever is guessed.

While a layer waits for its absent experts, the experts it has are already applied. From that partial stream the NEXT
layer's attention and router are run at once (the GPU is idle during the wait); the experts that router names and that are
absent are prefetched. When the layer's true stream is ready the next layer's true router runs: experts it names that were
not prefetched are read and waited for; wrong prefetches are wasted reads. Memory: LRU, CAP experts per layer.

Measured on the real model a layer at a time (21 texts): how often the guess names the true experts, and the time of a
token on the law of section 16.6 (a + b n ms for n experts read together, one channel, a read running is not interrupted),
against waiting for every read. WIDE = how many experts the guess may name (8 = the router's own top 8).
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
MODE = {"probe": False}; GUESS = {}; PART = {}
VAR = ["wait"] + [f"spec{w}" for w in WIDES]
MEM = {}; TLv = {}; CHv = {}; PEND = {}                # per (variant, text): LRU per layer; token clocks; prefetches in flight
ST = {v: dict(reads=0, waited=0, wasted=0, time=0.0, need=0, hit=0) for v in VAR}
REC = dict(n=0, top8=0.0, absent=0, absent_hit={w: 0 for w in WIDES})


def feed(self, streams):
    mlp = self.mlp; i = CUR["layer"]; n = CUR["text"]
    x, weights = self.mlp_hyper_connection(streams)
    gates = mx.softmax(mlp.gate(x).astype(mx.float32), axis=-1, precise=True)
    g = np.array(gates[0]).astype(np.float64)
    order = np.argsort(-g, axis=1)
    if MODE["probe"]:                                   # the next layer's router on the partial stream: only its guess is kept
        GUESS[n] = order[:, :max(WIDES)].copy(); return streams
    top = order[:, :K]; w = np.take_along_axis(g, top, 1); w = w / w.sum(1, keepdims=True); Tn = g.shape[0]
    guess = GUESS.get(n) if i > 0 else None
    present = np.zeros((Tn, K), bool)
    for v in VAR:
        key = (v, n); mem = MEM.setdefault((key, i), OrderedDict()); tl = TLv.setdefault(key, np.zeros(Tn)); ch = CHv.setdefault(key, np.zeros(Tn))
        pend = PEND.setdefault(key, np.zeros(Tn)); st = ST[v]; wide = int(v[4:]) if v != "wait" else 0
        if i == 0: tl[:] = 0.0; ch[:] = 0.0
        for t in range(Tn):
            tr = top[t].tolist(); r = tl[t] + ISSUE * TAU
            arr = {}                                      # prefetched for this cell: expert -> time its read is done
            if wide and guess is not None:                # issued half a layer step after the previous layer's router fired
                want = [e for e in guess[t, :wide].tolist() if e not in mem]
                if want:
                    done = max(ch[t], pend[t] + ISSUE * TAU) + A + Bm * len(want); ch[t] = done
                    arr = {e: done for e in want}; st["reads"] += len(want)
            for e in arr: mem[e] = 1                      # they are in memory (or on the way)
            need = [e for e in tr if e not in mem]        # must be read now and waited for
            wait_until = max([arr[e] for e in tr if e in arr], default=0.0)
            st["wasted"] += len([e for e in arr if e not in tr])
            if v == "wait" and guess is not None and t < Tn:
                pass
            moe = max(r, wait_until)
            if need:
                moe = max(moe, max(ch[t], r) + A + Bm * len(need)); ch[t] = max(ch[t], r) + A + Bm * len(need)
                for e in need: mem[e] = 1
            for e in tr: mem.move_to_end(e)
            st["reads"] += len(need); st["waited"] += len(need)
            if v == "wait": present[t] = [e not in need for e in tr]
            while len(mem) > CAP:
                for e in mem:
                    if e not in tr:
                        del mem[e]; break
                else: break
            tl[t] = moe + (1 - ISSUE) * TAU; pend[t] = r     # when this layer's router fired
            if i == NL - 1: st["time"] += tl[t]
    # statistics of the guess for this layer (made from the previous layer's partial stream of the waiting run)
    if guess is not None:
        REC["n"] += Tn * K; REC["top8"] += float((top[:, :, None] == guess[:, None, :K]).any(-1).sum())
    CUR["top"] = top
    ys = mlp.switch_mlp(x, mx.array(top[None].astype(np.int32))); mx.eval(ys)
    sh = mx.sigmoid(mlp.shared_expert_gate(x)) * mlp.shared_expert(x)
    y = (ys * mx.array(w[None].astype(np.float32)).astype(x.dtype)[..., None]).sum(axis=-2) + sh
    yp = (ys * mx.array((w * present)[None].astype(np.float32)).astype(x.dtype)[..., None]).sum(axis=-2) + sh
    PART[n] = self.mlp_hyper_connection.put(streams, yp, weights); mx.eval(PART[n])
    return self.mlp_hyper_connection.put(streams, y, weights)


qwen4_moe.DecoderLayer.feed = feed


extras = body.extras()
streams = {}
for n in ids:
    h = body.embed_tokens(mx.array([ids[n]])); st = mx.concatenate([h] * NHC, axis=-1); mx.eval(st); streams[n] = st
caches = {n: model.make_cache() for n in ids}
ats = []; at = 0
for two in extras: ats.append(at); at += 2 if two else 1
t00 = time.time()
for i, (layer, two) in enumerate(zip(layers, extras)):
    files = {p for p, k in where[i].values()}
    lazy = {}
    for p in files: lazy.update(mx.load(p))
    layer.mlp.switch_mlp.update(tree_unflatten([(name, lazy[k]) for name, (p, k) in where[i].items()]))
    CUR["layer"] = i
    for n in ids:
        CUR["text"] = n; cache = caches[n]; own = cache[ats[i]]; extra = cache[ats[i] + 1] if two else None
        out = layer(streams[n], mx.array([ids[n]]), own, extra); mx.eval(out); streams[n] = out
        cache[ats[i]] = None
        if two: cache[ats[i] + 1] = None
        if i + 1 < NL:                                       # the next layer's attention and router on the partial stream
            MODE["probe"] = True; CUR["layer"] = i + 1; tmp = model.make_cache(); nx = layers[i + 1]
            nx(PART[n], mx.array([ids[n]]), tmp[ats[i + 1]], tmp[ats[i + 1] + 1] if extras[i + 1] else None)
            MODE["probe"] = False; CUR["layer"] = i; del tmp
        del PART[n]
    lazy = {}
    for p in files: lazy.update(mx.load(p))
    layer.mlp.switch_mlp.update(tree_unflatten([(name, lazy[k]) for name, (p, k) in where[i].items()]))
    del lazy; mx.clear_cache(); evict(files)
    if i % 13 == 0 or i == NL - 1: guard(f"layer {i} ({time.time()-t00:.0f}s)")
print(f"the guess from the partial stream names {100*REC['top8']/max(REC['n'],1):.1f}% of the next layer's true 8 experts", flush=True)
out = {}
for v in VAR:
    st = ST[v]; ms = st["time"] / Ttot
    out[v] = dict(reads=st["reads"] / Ttot, waited=st["waited"] / Ttot, wasted=st["wasted"] / Ttot, ms=ms)
    print(f"   {v:7s}: reads {st['reads']/Ttot:6.1f} a token ({st['waited']/Ttot:5.1f} waited for, {st['wasted']/Ttot:5.1f} wasted) | {ms:.1f} ms | {1000/ms:.1f} tokens/s", flush=True)
json.dump(dict(out, guess_top8=REC["top8"] / max(REC["n"], 1), cap=CAP, a=A, b=Bm), open(OUT + f"/spec_route_cap{CAP}.json", "w"), indent=1)
guard("end")
