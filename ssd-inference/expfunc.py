"""(expfunc.py) How alike are experts as functions: their outputs on the same input. Derived from trace2.py: Record which experts Qwen4-35B-A3B's routers pick, token by token and layer by layer, on real text, WITHOUT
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


import mlx.nn as nn
STAT = {}
R = 32     # experts examined per cell, by router score
SAMPLE = set(range(0, 40, 3))


def feed(self, streams):
    i = IDX[id(self)]
    mlp = self.mlp
    x, weights = self.mlp_hyper_connection(streams)
    if i in SAMPLE:
        gates = mx.softmax(mlp.gate(x).astype(mx.float32), axis=-1, precise=True)
        order = mx.argsort(-gates, axis=-1)[..., :R]                       # (1, T, R) best first
        g = mx.take_along_axis(gates, order, axis=-1)
        y = mlp.switch_mlp(x, order).astype(mx.float32)[0]                 # (T, R, D): each expert's own output on this input
        mx.eval(y, g)
        Y = np.array(y).astype(np.float64); G = np.array(g[0]).astype(np.float64)
        T = Y.shape[0]
        nrm = np.linalg.norm(Y, axis=-1) + 1e-12
        U = Y / nrm[..., None]
        C = np.einsum("trd,tsd->trs", U, U)                                # cosines between experts' outputs, by rank
        w8 = G[:, :8] / G[:, :8].sum(-1, keepdims=True)
        block = np.einsum("tr,trd->td", w8, Y[:, :8]); bn = np.linalg.norm(block, axis=-1) + 1e-12
        st = STAT.setdefault(i, dict(n=0, cos_top8=0.0, cos_8_vs_next8=0.0, cos_adj=0.0, r2=np.zeros(8), r2_all=np.zeros(8), sub_best=np.zeros(8), sub_next=np.zeros(8), drop=np.zeros(8), mix=np.zeros(8), norm=np.zeros(R)))
        iu = np.triu_indices(8, 1)
        st["cos_top8"] += C[:, iu[0], iu[1]].mean(-1).sum()
        st["cos_8_vs_next8"] += C[:, :8, 8:16].mean((-1, -2)).sum()
        st["norm"] += nrm.sum(0)
        pool = Y[:, 8:R]                                                     # the 24 experts just below the chosen 8
        Gm = np.einsum("tpd,tqd->tpq", pool, pool) + 1e-6 * np.eye(R - 8)[None]
        for r in range(8):
            tgt = Y[:, r]
            rhs = np.einsum("tpd,td->tp", pool, tgt)
            coef = np.linalg.solve(Gm, rhs[..., None])[..., 0]
            fit = np.einsum("tp,tpd->td", coef, pool)
            st["r2"][r] += (1 - ((tgt - fit) ** 2).sum(-1) / (tgt ** 2).sum(-1)).sum()
            oth = np.delete(Y, r, axis=1)                                       # all 31 other experts examined, the other seven chosen ones included
            Go = np.einsum("tpd,tqd->tpq", oth, oth) + 1e-6 * np.eye(R - 1)[None]
            co = np.linalg.solve(Go, np.einsum("tpd,td->tp", oth, tgt)[..., None])[..., 0]
            fo = np.einsum("tp,tpd->td", co, oth)
            st["r2_all"][r] += (1 - ((tgt - fo) ** 2).sum(-1) / (tgt ** 2).sum(-1)).sum()
            # change of the layer's routed output, relative to its norm, when expert r is ...
            wr = w8[:, r][:, None]
            st["drop"][r] += (np.linalg.norm(wr * tgt, axis=-1) / bn).sum()                                   # dropped
            st["sub_next"][r] += (np.linalg.norm(wr * (tgt - Y[:, 8]), axis=-1) / bn).sum()                   # replaced by the 9th expert
            best = np.argmax(C[:, r, 8:R], axis=-1)                                                           # replaced by the most similar of the pool (an oracle)
            st["sub_best"][r] += (np.linalg.norm(wr * (tgt - pool[np.arange(T), best]), axis=-1) / bn).sum()
            st["mix"][r] += (np.linalg.norm(wr * (tgt - fit), axis=-1) / bn).sum()                            # replaced by the best mixture of the pool (an oracle)
        st["n"] += T
    return self.mlp_hyper_connection.put(streams, self.mlp(x), weights)


qwen4_moe.DecoderLayer.feed = feed


def read(path, n=40000):
    with open(path, "r", errors="replace") as f:
        return f.read(n)


def chat(q, a):
    try:
        p = tok.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True, tokenize=False, enable_thinking=False)
    except TypeError:
        p = tok.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True, tokenize=False)
    return p + a


import textwrap
man = subprocess.run("man tar | col -b", shell=True, capture_output=True, text=True).stdout
answers = json.load(open(OUT + "/chat_texts.json"))
texts = {
    "legal_license": read(BUILD + "/LICENSE"),
    "man_tar": man,
    "python_stdlib": read(textwrap.__file__),
    "c_code": read(OUT + "/ssdbench.c"),
    "json_config": read(BUILD + "/tokenizer_config.json"),
    "markdown_readme": read("/Users/you/locals/README.md"),
}
for name, (q, a) in answers.items():
    texts[name] = chat(q, a)
if ONLY:
    texts = {k: v for k, v in texts.items() if k in ONLY.split(",")}
names = list(texts)
ids = {n: tok.encode(texts[n])[:MAXT] for n in names}
for n in names:
    print(f"{n}: {len(ids[n])} tokens", flush=True)

caches = {n: model.make_cache() for n in names}
extras = body.extras()
logits = {n: np.zeros((len(ids[n]), NL, 256), np.float16) for n in names}
pred = {n: np.full((len(ids[n]), NL, len(LOOK), TOPP), 255, np.uint8) for n in names}
# streams per text, per chunk
streams = {}
for n in names:
    inp = mx.array([ids[n]])
    h = body.embed_tokens(inp)
    s = mx.concatenate([h] * body.args.hc_count, axis=-1)
    mx.eval(s)
    streams[n] = [s[:, lo: lo + CHUNK] for lo in range(0, len(ids[n]), CHUNK)]

at = 0
T0 = time.time(); read_s = 0.0; run_s = 0.0; bytes_read = 0
for i, (layer, two) in enumerate(zip(layers, extras)):
    # this layer's experts: fresh lazy arrays, read from the SSD now
    t0 = time.time()
    fresh, files = [], set()
    for name, (p, k) in where[i].items():
        files.add(p)
    lazy = {}
    for p in files:
        lazy.update(mx.load(p))
    for name, (p, k) in where[i].items():
        fresh.append((name, lazy[k]))
    layer.mlp.switch_mlp.update(tree_unflatten(fresh))
    arrs = [v for _, v in fresh]
    mx.eval(arrs)
    bytes_read += sum(a.nbytes for a in arrs)
    read_s += time.time() - t0
    t0 = time.time()
    for n in names:
        cache = caches[n]
        own = cache[at]; extra = cache[at + 1] if two else None
        outs = []
        for c, s in enumerate(streams[n]):
            lo = c * CHUNK
            part = mx.array([ids[n][lo: lo + CHUNK]])
            out = layer(s, part, own, extra)
            mx.eval(out)
            outs.append(out)
        streams[n] = outs
    run_s += time.time() - t0
    at += 2 if two else 1
    # drop the experts: lazy placeholders again, their buffers freed, their file pages out of the cache
    lazy = {}
    for p in files:
        lazy.update(mx.load(p))
    layer.mlp.switch_mlp.update(tree_unflatten([(name, lazy[k]) for name, (p, k) in where[i].items()]))
    del arrs, fresh, lazy
    mx.clear_cache()
    evict(files)
    if i % 5 == 0 or i == NL - 1:
        guard(f"layer {i}")
total = sum(len(v) for v in ids.values())
print(f"{total} tokens through {NL} layers in {time.time()-T0:.1f}s: reading experts {read_s:.1f}s ({bytes_read/1e9:.2f} GB, {bytes_read/1e9/read_s:.2f} GB/s), computing {run_s:.1f}s", flush=True)

# sanity: the model's next-token prediction on the last layer's streams for one text
n0 = names[0]
s = mx.concatenate(streams[n0], axis=1)
lg = model.language_model.lm_head(body.hyper_connection_mixer(s)) if hasattr(model.language_model, "lm_head") else None
if lg is not None:
    nxt = np.array(mx.argmax(lg[0], axis=-1))
    tgt = np.array(ids[n0][1:])
    print(f"sanity: next-token top-1 accuracy on {n0}: {(nxt[:-1] == tgt).mean():.3f}", flush=True)

print("layer | cosine among the chosen 8 | chosen 8 against the next 8 | share of a chosen expert's output explained by the best mixture of the next 24 (rank 1, 4, 8) | change of the layer's routed output when the 8th expert is dropped / replaced by the 9th / by the most similar of 24 / by the best mixture of 24")
out = {}
for i in sorted(STAT):
    st = STAT[i]; n = st["n"]
    out[i] = {k: (v / n).tolist() if isinstance(v, np.ndarray) else v / n for k, v in st.items() if k != "n"}
    o = out[i]
    print(f"   {i:2d} | {o['cos_top8']:+.3f} | {o['cos_8_vs_next8']:+.3f} | {o['r2'][0]:.3f} {o['r2'][3]:.3f} {o['r2'][7]:.3f} | all 31 others: {o['r2_all'][0]:.3f} {o['r2_all'][3]:.3f} {o['r2_all'][7]:.3f} | {o['drop'][7]:.3f} / {o['sub_next'][7]:.3f} / {o['sub_best'][7]:.3f} / {o['mix'][7]:.3f}", flush=True)
json.dump(out, open(OUT + "/expfunc2.json", "w"), indent=1)
guard("end")
