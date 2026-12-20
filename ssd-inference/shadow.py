"""(shadow.py) Is an expert, on the inputs the router actually sends it, nearly a small affine map? If so a few kilobytes in memory could stand in for it when it is absent.
(plan_eval.py) A skip schedule planned WITH foresight (from the exact routing of the whole text), run on the model.
(soft3.py) Missing experts dropped, not replaced: reads against quality, with the energy of the change at each layer. Derived from trace2.py: Record which experts Qwen4-35B-A3B's routers pick, token by token and layer by layer, on real text, WITHOUT
holding the model in memory: the dense weights (2.3 GB) stay resident, each layer's experts (0.37 GB) are read from
the SSD when the layer runs and dropped after it. All texts go through layer l before layer l+1 starts.

Plain mlx-lm modules (no Locals kernels). For each token and layer it keeps the router's logits (float16) and, for
lookahead j in LOOK, the experts layer l+j's router would pick if it read layer l's streams (before layer l's experts)
through its own hyper-connection: a prediction available j layers early.
Stops if the Mac's free memory falls under 15%.
"""
import os, subprocess, sys, time, json, re, glob, struct
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np
import mlx.core as mx
from mlx.utils import tree_flatten, tree_unflatten

sys.path.insert(0, "/Users/you/locals")
BUILD = os.path.expanduser("~/models/Qwen4-35B-A3B-MLX-mixed-3-4bit")
OUT = "/Users/you/locals/results/ssd-research"
LOOK = (1, 2, 4, 8)
TOPP = 32
CHUNK = int(os.environ.get("CHUNK", "256"))
MAXT = int(os.environ.get("MAXT", "1024"))
TAG = os.environ.get("TAG", "trace")
ONLY = os.environ.get("ONLY")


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

# where each layer's experts live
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
IDX = {id(l): i for i, l in enumerate(layers)}
REC = {}


CUR = {}


def feed(self, streams):
    """The layer's experts with the applied set and weights decided by CUR['choose'](log-probabilities) -> (ids (T, 8), weights (T, 8))."""
    mlp = self.mlp
    x, weights = self.mlp_hyper_connection(streams)
    gates = mx.softmax(mlp.gate(x).astype(mx.float32), axis=-1, precise=True)
    inds, wts = CUR["choose"](np.array(gates[0]).astype(np.float64))
    inds = mx.array(inds[None].astype(np.int32)); wts = mx.array(wts[None].astype(np.float32)).astype(x.dtype)
    y = (mlp.switch_mlp(x, inds) * wts[..., None]).sum(axis=-2)
    y = y + mx.sigmoid(mlp.shared_expert_gate(x)) * mlp.shared_expert(x)
    return self.mlp_hyper_connection.put(streams, y, weights)


qwen4_moe.DecoderLayer.feed = feed




from collections import OrderedDict
K, E = 8, 256
T = int(os.environ.get("T", "768")); CAP = int(os.environ.get("CAP", "26"))
MUS = [float(x) for x in os.environ.get("MUS", "3,5,8").split(",")]
NUS = [0.012, 0.02, 0.03, 0.045, 0.07]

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
Ttot = sum(len(v) for v in ids.values())
print(f"{len(ids)} texts, {Ttot} tokens", flush=True)


import mlx.nn as nn
SAMPLE = [int(x) for x in os.environ.get("LAYERS", "0,5,10,15,20,25,30,35,39").split(",")]
REC = {}
names_ = list(ids)
TRAIN = set(names_[0::2])          # shadows are fitted on half of the texts and judged on the other half

def feed(self, streams):
    i = IDX[id(self)]
    mlp = self.mlp
    x, weights = self.mlp_hyper_connection(streams)
    gates = mx.softmax(mlp.gate(x).astype(mx.float32), axis=-1, precise=True)
    k = mlp.top_k
    inds = mx.argpartition(gates, kth=-k, axis=-1)[..., -k:]
    scores = mx.take_along_axis(gates, inds, axis=-1); scores = scores / scores.sum(axis=-1, keepdims=True)
    y = mlp.switch_mlp(x, inds)
    if i in SAMPLE:
        mx.eval(y, x, inds, scores)
        REC.setdefault(i, []).append((CUR["name"], np.array(x[0].astype(mx.float32)), np.array(y[0].astype(mx.float32)), np.array(inds[0]), np.array(scores[0].astype(mx.float32))))
    out = (y * scores[..., None].astype(y.dtype)).sum(axis=-2)
    out = out + mx.sigmoid(mlp.shared_expert_gate(x)) * mlp.shared_expert(x)
    return self.mlp_hyper_connection.put(streams, out, weights)

qwen4_moe.DecoderLayer.feed = feed
IDX = {id(l): i for i, l in enumerate(layers)}
CUR = {}
RANKS = (1, 4, 16, 64)

def analyse(i):
    recs = REC.pop(i)
    tr = [r for r in recs if r[0] in TRAIN]; te = [r for r in recs if r[0] not in TRAIN]
    def flat(rs):
        X = np.concatenate([r[1] for r in rs]); Y = np.concatenate([r[2] for r in rs]); I = np.concatenate([r[3] for r in rs]); W = np.concatenate([r[4] for r in rs])
        return X, Y, I, W
    Xa, Ya, Ia, Wa = flat(tr); Xb, Yb, Ib, Wb = flat(te)
    tot = dict(energy=0.0, const=0.0, direction=0.0, lin=0.0, **{f"sub{r}": 0.0 for r in RANKS}, **{f"lin{r}": 0.0 for r in RANKS})
    wtot = dict(tot); cosx = []; nexp = 0; uses = 0
    for e in range(E):
        ma = np.argwhere(Ia == e); mb = np.argwhere(Ib == e)
        if len(ma) < 40 or len(mb) < 20: continue
        xa = Xa[ma[:, 0]].astype(np.float64); ya = Ya[ma[:, 0], ma[:, 1]].astype(np.float64)
        xb = Xb[mb[:, 0]].astype(np.float64); yb = Yb[mb[:, 0], mb[:, 1]].astype(np.float64); wb = Wb[mb[:, 0], mb[:, 1]].astype(np.float64)
        nexp += 1; uses += len(mb)
        mean_y = ya.mean(0); mean_x = xa.mean(0)
        cosx.append(float(((xb @ mean_x) / (np.linalg.norm(xb, axis=1) * np.linalg.norm(mean_x) + 1e-12)).mean()))
        def acc(key, pred):
            r = ((yb - pred) ** 2).sum(1); tot[key] += r.sum(); wtot[key] += (wb ** 2 * r).sum()
        e0 = (yb ** 2).sum(1); tot["energy"] += e0.sum(); wtot["energy"] += (wb ** 2 * e0).sum()
        acc("const", mean_y[None])
        d = mean_y / (np.linalg.norm(mean_y) + 1e-12); acc("direction", (yb @ d)[:, None] * d[None])        # best multiple of the mean direction (oracle scale)
        # the expert's outputs lie near a subspace? (uncentred principal directions of the training outputs; oracle coefficients)
        U, S, Vt = np.linalg.svd(ya, full_matrices=False)
        for r in RANKS:
            V = Vt[:r]; acc(f"sub{r}", (yb @ V.T) @ V)
        # an affine map fitted from input to output (ridge, dual form), then cut to rank r
        xc = xa - mean_x; yc = ya - mean_y
        Kt = xc @ xc.T; lam = 0.05 * np.trace(Kt) / len(Kt)
        alpha = np.linalg.solve(Kt + lam * np.eye(len(Kt)), yc)
        fit_tr = Kt @ alpha; pred = (xb - mean_x) @ xc.T @ alpha
        acc("lin", mean_y[None] + pred)
        U2, S2, V2t = np.linalg.svd(fit_tr, full_matrices=False)
        for r in RANKS:
            V = V2t[:r]; acc(f"lin{r}", mean_y[None] + (pred @ V.T) @ V)
    line = f"layer {i:2d}: {nexp} experts judged on {uses} uses; cosine of an input to the expert's mean input {np.mean(cosx):.2f}; share of an expert's output explained by"
    res = {}
    for key in ["const", "direction"] + [f"sub{r}" for r in RANKS] + ["lin"] + [f"lin{r}" for r in RANKS]:
        res[key] = 1 - tot[key] / tot["energy"]; res[key + "_w"] = 1 - wtot[key] / wtot["energy"]
    print(line, flush=True)
    print(f"      its mean output {res['const']:.3f} | the mean's direction, best scale {res['direction']:.3f} | a subspace of its past outputs, rank 1/4/16/64 (best coefficients): " + " ".join(f"{res['sub'+str(r)]:.3f}" for r in RANKS), flush=True)
    print(f"      an affine map of the input fitted on other texts: full {res['lin']:.3f}; cut to rank 1/4/16/64: " + " ".join(f"{res['lin'+str(r)]:.3f}" for r in RANKS), flush=True)
    return res

extras = body.extras()
streams = {}
for n in ids:
    inp = mx.array([ids[n]]); h = body.embed_tokens(inp)
    st = mx.concatenate([h] * body.args.hc_count, axis=-1); mx.eval(st); streams[n] = st
caches = {n: model.make_cache() for n in ids}
at = 0; out_all = {}
for i, (layer, two) in enumerate(zip(layers, extras)):
    files = {p for p, k in where[i].values()}
    lazy = {}
    for p in files: lazy.update(mx.load(p))
    layer.mlp.switch_mlp.update(tree_unflatten([(name, lazy[k]) for name, (p, k) in where[i].items()]))
    for n in ids:
        CUR["name"] = n
        cache = caches[n]; own = cache[at]; extra = cache[at + 1] if two else None
        out = layer(streams[n], mx.array([ids[n]]), own, extra); mx.eval(out); streams[n] = out
        cache[at] = None
        if two: cache[at + 1] = None
    at += 2 if two else 1
    lazy = {}
    for p in files: lazy.update(mx.load(p))
    layer.mlp.switch_mlp.update(tree_unflatten([(name, lazy[k]) for name, (p, k) in where[i].items()]))
    del lazy; mx.clear_cache(); evict(files)
    if i in SAMPLE: out_all[i] = analyse(i)
json.dump(out_all, open(OUT + "/shadow.json", "w"), indent=1)
guard("end")
