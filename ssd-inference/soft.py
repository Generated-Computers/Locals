"""(soft.py) Reads against change of output when the router prefers experts already in memory. Derived from trace2.py: Record which experts Qwen4-35B-A3B's routers pick, token by token and layer by layer, on real text, WITHOUT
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
    """The layer's experts with the routing decided by CUR['choose'] (numpy log-probabilities -> (T, 8) expert ids)."""
    mlp = self.mlp
    x, weights = self.mlp_hyper_connection(streams)
    gates = mx.softmax(mlp.gate(x).astype(mx.float32), axis=-1, precise=True)
    logp = np.log(np.maximum(np.array(gates[0]), 1e-30))
    inds = mx.array(CUR["choose"](logp)[None].astype(np.int32))
    scores = mx.take_along_axis(gates, inds, axis=-1)
    scores = (scores / scores.sum(axis=-1, keepdims=True)).astype(x.dtype)
    y = (mlp.switch_mlp(x, inds) * scores[..., None]).sum(axis=-2)
    y = y + mx.sigmoid(mlp.shared_expert_gate(x)) * mlp.shared_expert(x)
    return self.mlp_hyper_connection.put(streams, y, weights)


qwen4_moe.DecoderLayer.feed = feed



from collections import OrderedDict
K, E = 8, 256
T = int(os.environ.get("T", "512"))

def read(path, n=40000):
    with open(path, "r", errors="replace") as f:
        return f.read(n)
import textwrap
man = subprocess.run("man tar | col -b", shell=True, capture_output=True, text=True).stdout
answers = json.load(open(OUT + "/chat_texts.json"))
def chat(q, a):
    try: p = tok.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True, tokenize=False, enable_thinking=False)
    except TypeError: p = tok.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True, tokenize=False)
    return p + a
texts = {"python_stdlib": read(textwrap.__file__), "man_tar": man, "markdown_readme": read("/Users/you/locals/README.md"),
         "chat_code": chat(*answers["chat_code"]), "chat_explain": chat(*answers["chat_explain"])}
ids = {n: tok.encode(t)[:T] for n, t in texts.items()}
CAPS = [int(x) for x in os.environ.get("CAPS", "13,26,51").split(",")]       # experts kept per layer: 5%, 10%, 20%
MODES = [("bias", 0.25), ("bias", 0.5), ("bias", 0.75), ("bias", 1.0), ("bias", 1.5)]
configs = [("exact", 0.0, 0)] + [(m, b, c) for c in CAPS for m, b in MODES]
seqs = [(n, cfg) for n in ids for cfg in configs]
print(f"{len(ids)} texts, {len(configs)} configurations, {len(seqs)} sequences, {sum(len(ids[n]) for n, _ in seqs)} rows", flush=True)

reads = {s: 0 for s in seqs}; regret = {s: 0.0 for s in seqs}; changed = {s: 0 for s in seqs}
exact_reads = {(n, c): 0 for n in ids for c in CAPS}

def chooser(seq):
    n, (mode, beta, cap) = seq
    def choose(logp):
        Tn = logp.shape[0]; out = np.zeros((Tn, K), np.int64)
        true = np.argpartition(-logp, K - 1, axis=1)[:, :K]
        if mode == "exact":
            # the reads plain LRU would make at each capacity, from the same routing
            for c in CAPS:
                lru = OrderedDict(); r = 0
                for t in range(Tn):
                    for e in true[t].tolist():
                        if e in lru: lru.move_to_end(e)
                        else:
                            r += 1; lru[e] = 1
                            if len(lru) > c: lru.popitem(last=False)
                exact_reads[(n, c)] += r
            return true
        lru = OrderedDict(); r = 0; reg = 0.0; ch = 0
        for t in range(Tn):
            lp = logp[t]; tr = true[t]
            if mode == "bias":
                sc = lp.copy()
                if lru: sc[list(lru.keys())] += beta
                use = np.argpartition(-sc, K - 1)[:K]; fetch = use
            else:
                have = np.fromiter(lru.keys(), dtype=np.int64, count=len(lru))
                if len(have) >= K:
                    use = have[np.argpartition(-lp[have], K - 1)[:K]]
                else:                                  # cold start: fill with the best experts not in memory
                    rest = np.setdiff1d(tr, have)[: K - len(have)]
                    more = np.setdiff1d(np.argsort(-lp), np.concatenate([have, rest]), assume_unique=False)[: K - len(have) - len(rest)]
                    use = np.concatenate([have, rest, more]).astype(np.int64)
                fetch = tr if mode == "late" else use  # 'late': the true experts are read for later tokens; 'only': nothing more is read
            for e in fetch.tolist():
                if e in lru: lru.move_to_end(e)
                else:
                    r += 1; lru[e] = 1
            for e in use.tolist():
                if e in lru: lru.move_to_end(e)
            while len(lru) > cap: lru.popitem(last=False)
            out[t] = use
            reg += float(np.exp(lp[tr]).sum() - np.exp(lp[use]).sum()); ch += K - len(np.intersect1d(use, tr))
        reads[seq] += r; regret[seq] += reg; changed[seq] += ch
        return out
    return choose

body_ = body
extras = body.extras()
streams = {}
for s in seqs:
    inp = mx.array([ids[s[0]]]); h = body.embed_tokens(inp)
    st = mx.concatenate([h] * body.args.hc_count, axis=-1); mx.eval(st); streams[s] = st
caches = {s: model.make_cache() for s in seqs}
at = 0; t00 = time.time()
for i, (layer, two) in enumerate(zip(layers, extras)):
    files = {p for p, k in where[i].values()}
    lazy = {}
    for p in files: lazy.update(mx.load(p))
    layer.mlp.switch_mlp.update(tree_unflatten([(name, lazy[k]) for name, (p, k) in where[i].items()]))
    for s in seqs:
        CUR["choose"] = chooser(s)
        cache = caches[s]; own = cache[at]; extra = cache[at + 1] if two else None
        out = layer(streams[s], mx.array([ids[s[0]]]), own, extra)
        mx.eval(out); streams[s] = out
        cache[at] = None
        if two: cache[at + 1] = None
    at += 2 if two else 1
    lazy = {}
    for p in files: lazy.update(mx.load(p))
    layer.mlp.switch_mlp.update(tree_unflatten([(name, lazy[k]) for name, (p, k) in where[i].items()]))
    del lazy; mx.clear_cache(); evict(files)
    if i % 8 == 0 or i == NL - 1: guard(f"layer {i} ({time.time()-t00:.0f}s)")

# outputs
res = {}
def head(st):
    return model.language_model.lm_head(body.hyper_connection_mixer(st)).astype(mx.float32)[0]
for n in ids:
    Tn = len(ids[n]); tgt = mx.array(ids[n][1:])
    base = head(streams[(n, configs[0])]); blp = base - mx.logsumexp(base, axis=-1, keepdims=True); bam = mx.argmax(base, axis=-1)
    bp = mx.exp(blp); mx.eval(blp, bam, bp)
    acc0 = float((bam[:-1] == tgt).astype(mx.float32).mean().item())
    nll0 = float((-mx.take_along_axis(blp[:-1], tgt[:, None], axis=-1)).mean().item())
    for cfg in configs[1:]:
        lg = head(streams[(n, cfg)]); lp = lg - mx.logsumexp(lg, axis=-1, keepdims=True); am = mx.argmax(lg, axis=-1)
        kl = (bp * (blp - lp)).sum(axis=-1)
        agree = (am == bam).astype(mx.float32)
        skip = 16                                               # ignore the first tokens (cold caches)
        row = dict(agree=float(agree[skip:].mean().item()), kl=float(kl[skip:].mean().item()), kl_median=float(mx.sort(kl[skip:])[(Tn - skip) // 2].item()),
                   acc=float((am[:-1] == tgt).astype(mx.float32).mean().item()), acc0=acc0, nll0=nll0,
                   nll=float((-mx.take_along_axis(lp[:-1], tgt[:, None], axis=-1)).mean().item()),
                   reads=reads[(n, cfg)] / Tn, lru_reads=exact_reads[(n, cfg[2])] / Tn, regret=regret[(n, cfg)] / Tn / NL, changed=changed[(n, cfg)] / Tn / NL)
        res[f"{n}|{cfg[0]}|{cfg[1]}|{cfg[2]}"] = row
        del lg, lp, kl
    del base, blp, bp; mx.clear_cache()
json.dump(res, open(OUT + "/soft.json", "w"), indent=1)
print("\nmean over texts. reads = expert reads per token; agree = same most likely next token as the unchanged model; KL in nats; acc = next-token accuracy on the text (unchanged model: %.3f)" % np.mean([r["acc0"] for r in res.values()]))
print("log-loss of the unchanged model on the texts: %.4f nats a token" % np.mean([r["nll0"] for r in res.values()]))
print("kept per layer | routing | reads | plain LRU reads | agree | mean KL | median KL | acc | log-loss | experts changed per cell")
for c in CAPS:
    for m, b in MODES:
        rows = [res[f"{n}|{m}|{b}|{c}"] for n in ids]
        f = lambda k: np.mean([r[k] for r in rows])
        print(f"   {c:3d} ({100*c/256:4.1f}%) | {m:4s} {b:4.2f} | {f('reads'):6.1f} | {f('lru_reads'):6.1f} | {100*f('agree'):5.1f}% | {f('kl'):.4f} | {f('kl_median'):.4f} | {f('acc'):.3f} | {f('nll'):.4f} | {f('changed'):.2f}", flush=True)
guard("end")
