"""(shadow_row.py) A SHADOW PASS FOR EXACT GENERATION. The exact pass must wait at each layer that misses an expert. A
shadow pass of the same token uses only the experts in memory (absent ones left out) and so never waits: it reaches
every layer early and its routers name experts to read before the exact pass arrives. Exact, no training: the shadow's
output is used only to issue reads.

Pass A: the exact model; the true requests (they fix what is in memory: LRU, CAP experts a layer).
Pass S (each CAP): the whole token on the experts in memory only, from the first layer to the last; its routers' top 8
are the guesses. RESYNC=r: the shadow takes the exact stream again every r layers (a shadow that is restarted).
Saved for shadow_sim.py: true requests and guesses, per text (shadow_cap<CAP>[_r<r>].npz)."""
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


TOPS = {}; GUESS = {}; PRES = {}; PASS = {"s": False}; EXACT = {}
CAPS = [int(v) for v in os.environ.get("CAPS", "26,51,77,102").split(",")]; RESYNC = int(os.environ.get("RESYNC", "0"))


def feed(self, streams):
    mlp = self.mlp; i = CUR["layer"]; n = CUR["text"]
    x, weights = self.mlp_hyper_connection(streams)
    gates = mx.softmax(mlp.gate(x).astype(mx.float32), axis=-1, precise=True)
    g = np.array(gates[0]).astype(np.float64)
    top = np.argsort(-g, axis=1)[:, :K]; w = np.take_along_axis(g, top, 1); w = w / w.sum(1, keepdims=True)
    sh = mx.sigmoid(mlp.shared_expert_gate(x)) * mlp.shared_expert(x)
    ys = mlp.switch_mlp(x, mx.array(top[None].astype(np.int32)))
    if PASS["s"]:
        GUESS[(n, i)] = top.copy(); w = w * np.take_along_axis(PRES[(n, i)], top, 1)
    else: TOPS[(n, i)] = top.copy()
    return self.mlp_hyper_connection.put(streams, (ys * mx.array(w[None].astype(np.float32)).astype(x.dtype)[..., None]).sum(axis=-2) + sh, weights)


qwen4_moe.DecoderLayer.feed = feed
extras = body.extras(); ats = []; at = 0
for two in extras: ats.append(at); at += 2 if two else 1


def load_layer(j):
    lazy = {}
    for p in {p for p, k in where[j].values()}: lazy.update(mx.load(p))
    layers[j].mlp.switch_mlp.update(tree_unflatten([(name, lazy[k]) for name, (p, k) in where[j].items()]))


def unload_layer(j):
    files = {p for p, k in where[j].values()}; lazy = {}
    for p in files: lazy.update(mx.load(p))
    layers[j].mlp.switch_mlp.update(tree_unflatten([(name, lazy[k]) for name, (p, k) in where[j].items()]))
    del lazy; mx.clear_cache(); evict(files)


def run():
    streams = {}
    for n in ids:
        h = body.embed_tokens(mx.array([ids[n]])); st = mx.concatenate([h] * NHC, axis=-1); mx.eval(st); streams[n] = st
    caches = {n: model.make_cache() for n in ids}; t00 = time.time()
    for i in range(NL):
        load_layer(i)
        for n in ids:
            CUR["layer"] = i; CUR["text"] = n; cache = caches[n]; tk = mx.array([ids[n]])
            if PASS["s"] and RESYNC and i % RESYNC == 0 and i: streams[n] = mx.array(EXACT[(n, i)]).view(mx.bfloat16)
            out = layers[i](streams[n], tk, cache[ats[i]], cache[ats[i] + 1] if extras[i] else None); mx.eval(out); streams[n] = out
            if not PASS["s"] and RESYNC and (i + 1) % RESYNC == 0: EXACT[(n, i + 1)] = np.array(out.view(mx.uint16))
            cache[ats[i]] = None
            if extras[i]: cache[ats[i] + 1] = None
        unload_layer(i)
        if i % 13 == 0 or i == NL - 1: guard(f"layer {i} ({time.time()-t00:.0f}s)")


run(); print("pass A done", flush=True)
PASS["s"] = True
for CAP in CAPS:
    for n in ids:
        Tn = len(ids[n])
        for i in range(NL):
            P = np.zeros((Tn, E), bool); mem = OrderedDict(); top = TOPS[(n, i)]
            for t in range(Tn):
                if mem: P[t, list(mem.keys())] = True
                for e in top[t].tolist(): mem[e] = 1; mem.move_to_end(e)
                while len(mem) > CAP: mem.popitem(last=False)
            PRES[(n, i)] = P
    GUESS.clear(); run()
    rec = np.zeros(NL); tot = 0
    for n in ids:
        for i in range(NL): rec[i] += (TOPS[(n, i)][:, :, None] == GUESS[(n, i)][:, None, :]).any(-1).sum()
        tot += len(ids[n]) * K
    rec /= tot
    print(f"memory {CAP}: share of a layer's true 8 experts the shadow names, layers 0-9 {100*rec[:10].mean():.1f}%, 10-19 {100*rec[10:20].mean():.1f}%, 20-29 {100*rec[20:30].mean():.1f}%, 30-39 {100*rec[30:].mean():.1f}%, all {100*rec.mean():.1f}%", flush=True)
    np.savez_compressed(OUT + f"/shadow_cap{CAP}" + (f"_r{RESYNC}" if RESYNC else "") + ".npz", names=np.array(list(ids)), recall=rec,
                        **{f"top/{n}": np.stack([TOPS[(n, i)] for i in range(NL)], 1).astype(np.int16) for n in ids}, **{f"guess/{n}": np.stack([GUESS[(n, i)] for i in range(NL)], 1).astype(np.int16) for n in ids})
guard("end")
