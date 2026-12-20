"""Record which experts Qwen4-35B-A3B's routers pick, token by token and layer by layer, on real text, WITHOUT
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
ACC = {}
CUR = {"name": None, "train": True, "V": None, "M": None}
RS = (26, 51, 128, 256)          # rows of an expert's hidden layer kept (of 512)
JS = (7, 6, 4, 2)                # experts kept (of 8), by router weight
PS = (128, 256, 512, 1024)       # input subspace dimensions (of 2048)


def add(i, key, val):
    d = ACC.setdefault(i, {}); s, c = d.get(key, (0.0, 0)); d[key] = (s + float(val.sum().item()), c + val.size)


def feed(self, streams):
    i = IDX[id(self)]
    x, weights = self.mlp_hyper_connection(streams)
    mlp = self.mlp; sw = mlp.switch_mlp; k = mlp.top_k
    gates = mx.softmax(mlp.gate(x), axis=-1, precise=True)
    inds = mx.argpartition(gates, kth=-k, axis=-1)[..., -k:]
    sc = mx.take_along_axis(gates, inds, axis=-1); sc = sc / sc.sum(axis=-1, keepdims=True)
    xe = mx.expand_dims(x, (-2, -3))
    up = sw.up_proj(xe, inds); gate = sw.gate_proj(xe, inds)
    h = (nn.silu(gate.astype(mx.float32)) * up.astype(mx.float32))                # (1, T, 8, 1, 512)
    y = sw.down_proj(h.astype(x.dtype), inds).squeeze(-2).astype(mx.float32)        # (1, T, 8, 2048)
    scf = sc.astype(mx.float32)
    Y = (y * scf[..., None]).sum(axis=-2)
    shared = (mx.sigmoid(mlp.shared_expert_gate(x)) * mlp.shared_expert(x)).astype(mx.float32)
    out = Y + shared
    nout = mx.sqrt((out * out).sum(-1)) + 1e-9
    nY = mx.sqrt((Y * Y).sum(-1)) + 1e-9
    add(i, "routed share of the block output", nY / nout)
    # (a) only the largest rows of each expert's hidden layer
    ah = mx.abs(h); srt = mx.sort(ah, axis=-1)
    e2 = (h * h); tot = e2.sum(-1) + 1e-12
    for r in RS:
        thr = srt[..., 512 - r: 512 - r + 1]
        hm = mx.where(ah >= thr, h, 0.0)
        yr = sw.down_proj(hm.astype(x.dtype), inds).squeeze(-2).astype(mx.float32)
        Yr = (yr * scf[..., None]).sum(axis=-2); d = Yr - Y
        add(i, f"rows {r}: error / block output", mx.sqrt((d * d).sum(-1)) / nout)
        add(i, f"rows {r}: share of hidden energy", (hm * hm).sum(-1) / tot)
    # (b) only the experts with the largest router weights
    order = mx.argsort(-scf, axis=-1)
    rank = mx.argsort(order, axis=-1)
    for j in JS:
        keep = (rank < j).astype(mx.float32); w = scf * keep
        Yj = (y * w[..., None]).sum(axis=-2); d = Yj - Y
        add(i, f"experts {j}: error / block output", mx.sqrt((d * d).sum(-1)) / nout)
        wn = w / w.sum(-1, keepdims=True)
        Yn = (y * wn[..., None]).sum(axis=-2); d = Yn - Y
        add(i, f"experts {j} renormalised: error / block output", mx.sqrt((d * d).sum(-1)) / nout)
    # (c) the experts' input projections see only the top-p directions of the inputs of this layer
    xf = x.astype(mx.float32)
    if CUR["train"]:
        a = np.array(xf[0]).astype(np.float64)
        CUR["M"] = (a.T @ a) if CUR["M"] is None else CUR["M"] + a.T @ a
    else:
        V = CUR["V"]
        for p in PS:
            Vp = V[:, :p]
            xp = ((xf @ Vp) @ Vp.T)
            add(i, f"subspace {p}: input energy outside", ((xf - xp) ** 2).sum(-1) / ((xf * xf).sum(-1) + 1e-12))
            xpe = mx.expand_dims(xp.astype(x.dtype), (-2, -3))
            hp = nn.silu(sw.gate_proj(xpe, inds).astype(mx.float32)) * sw.up_proj(xpe, inds).astype(mx.float32)
            yp = sw.down_proj(hp.astype(x.dtype), inds).squeeze(-2).astype(mx.float32)
            Yp = (yp * scf[..., None]).sum(axis=-2); d = Yp - Y
            add(i, f"subspace {p}: error / block output", mx.sqrt((d * d).sum(-1)) / nout)
    REC["logits"] = gates; REC["preds"] = [None] * len(LOOK)
    return self.mlp_hyper_connection.put(streams, out.astype(streams.dtype), weights)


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
names = [n for n in ["legal_license", "python_stdlib", "man_tar", "chat_explain", "chat_code", "json_config", "markdown_readme", "c_code", "chat_russian", "chat_json"] if n in texts]
TRAIN = set(names[:6])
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
    CUR['M'] = None
    for n in names:
        CUR['name'] = n; CUR['train'] = n in TRAIN
        if not CUR['train'] and CUR['V'] is None:
            w, v = np.linalg.eigh(CUR['M']); CUR['V'] = mx.array(v[:, ::-1].astype(np.float32).copy())
        cache = caches[n]
        own = cache[at]; extra = cache[at + 1] if two else None
        outs = []
        for c, s in enumerate(streams[n]):
            lo = c * CHUNK
            part = mx.array([ids[n][lo: lo + CHUNK]])
            out = layer(s, part, own, extra)
            lg, preds = REC["logits"], REC["preds"]
            mx.eval(out, lg, [p for p in preds if p is not None])
            L = part.shape[1]
            for a, p in enumerate(preds):
                if p is not None:
                    pred[n][lo: lo + L, i + LOOK[a], a] = np.array(p[0]).astype(np.uint8)
            outs.append(out)
        streams[n] = outs
    run_s += time.time() - t0
    CUR['V'] = None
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

keys = list(ACC[0].keys()) + [k for k in ACC[NL - 1] if k not in ACC[0]]
final = {}
for k in keys:
    per = [ACC[i][k][0] / ACC[i][k][1] for i in range(NL) if k in ACC[i]]
    final[k] = dict(mean=float(np.mean(per)), min=float(np.min(per)), max=float(np.max(per)), per_layer=[round(float(v), 4) for v in per])
    print(f"{k:48s} mean over layers {np.mean(per):.3f}   min {np.min(per):.3f}   max {np.max(per):.3f}", flush=True)
json.dump(final, open(f"{OUT}/{TAG}.json", "w"), indent=1)
print("saved", flush=True)
guard("end")
