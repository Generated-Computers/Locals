"""(soft3.py) Missing experts dropped, not replaced: reads against quality, with the energy of the change at each layer. Derived from trace2.py: Record which experts Qwen4-35B-A3B's routers pick, token by token and layer by layer, on real text, WITHOUT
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
T = int(os.environ.get("T", "384")); CAP = int(os.environ.get("CAP", "26"))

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
if os.environ.get("BIG"):
    import heapq, argparse, json as _j, collections, shlex, glob as _g, statistics, difflib, fractions, csv, string, bisect, calendar, cmd, copy, fnmatch
    for m in (heapq, argparse, _j.decoder, collections, shlex, statistics, difflib, fractions, csv, string, bisect, calendar, cmd, copy, fnmatch):
        texts["py_" + m.__name__] = read(m.__file__)[3000:]            # past the licence and module docstring
    for c in ("ls", "find", "ssh", "curl", "awk", "sed", "grep", "git", "zip", "ps", "rsync", "make"):
        t = subprocess.run(f"man {c} | col -b", shell=True, capture_output=True, text=True).stdout
        if len(t) > 6000: texts["man_" + c] = t[1500:]
    for p in sorted(_g.glob("/Users/you/locals/docs/*/README.md"))[:10]:
        texts["doc_" + p.split("/")[-2]] = read(p)
    texts["chat_russian"] = chat(*answers["chat_russian"]); texts["chat_json"] = chat(*answers["chat_json"])
ids = {n: tok.encode(t)[:T] for n, t in texts.items()}
spec = json.load(open(os.environ["SPEC"]))       # name -> {"rule": "bias"|"drop"|"exact", "x": value, "renorm": bool}
names = list(spec)
seqs = [(n, c) for n in ids for c in names]
print(f"{len(ids)} texts, {len(names)} configurations, cache {CAP} a layer", flush=True)
acc = {s: dict(reads=0, energy=0.0, dropped=0, changed=0, flagged=0) for s in seqs}
GATE = {}
for c in spec.values():
    if "gate" in c and c["gate"]["file"] not in GATE: GATE[c["gate"]["file"]] = dict(np.load(OUT + "/" + c["gate"]["file"]))

def chooser(seq):
    n, name = seq; cfg = spec[name]; rule = cfg["rule"]; xv = float(cfg.get("x", 0.0)); renorm = bool(cfg.get("renorm", True))
    lru = OrderedDict()
    st = acc[seq]
    flag = None
    if "gate" in cfg:                                   # positions where an earlier pass was not confident: route exactly there
        gt = cfg["gate"]; arr = GATE[gt["file"]][f"{n}|{gt['cfg']}|{gt.get('field', 'maxp')}"]
        flag = arr < gt["thr"]
        st["flagged"] = int(flag.sum())
    def choose(g):
        Tn = g.shape[0]; out = np.zeros((Tn, K), np.int64); wt = np.zeros((Tn, K))
        true = np.argsort(-g, axis=1)[:, :K]
        for t in range(Tn):
            tr = true[t]; w = g[t, tr]; w = w / w.sum()
            if rule == "bias":
                sc = np.log(np.maximum(g[t], 1e-30))
                if lru and xv and not (flag is not None and flag[t]): sc[list(lru.keys())] += xv
                use = np.argsort(-sc)[:K]; wu = g[t, use]; wu = wu / wu.sum()
                fetch = [e for e in use.tolist() if e not in lru]
            else:
                keep = np.array([(e in lru) or rule == "exact" or w[j] >= xv for j, e in enumerate(tr.tolist())])
                if not keep.any(): keep[0] = True
                use = tr; wu = np.where(keep, w, 0.0)
                if renorm: wu = wu / wu.sum()
                fetch = [e for j, e in enumerate(tr.tolist()) if keep[j] and e not in lru]
                st["dropped"] += int((~keep).sum())
            # energy of the change of the routed output under orthogonal, equal-norm experts: sum over experts of (w - w')^2 / sum w^2
            d = dict(zip(tr.tolist(), w.tolist())); e2 = 0.0
            for e, v in zip(use.tolist(), wu.tolist()):
                e2 += (d.pop(e, 0.0) - v) ** 2
            e2 += sum(v * v for v in d.values())
            st["energy"] += e2 / float((w * w).sum())
            st["changed"] += K - len(set(use.tolist()) & set(tr.tolist())) if rule == "bias" else 0
            for e, v in zip(use.tolist(), wu.tolist()):
                if e in lru and v > 0: lru.move_to_end(e)
            for e in fetch:
                st["reads"] += 1; lru[e] = 1
            while len(lru) > CAP: lru.popitem(last=False)
            out[t] = use; wt[t] = wu
        return out, wt
    return choose

extras = body.extras()
streams = {}
for s in seqs:
    inp = mx.array([ids[s[0]]]); h = body.embed_tokens(inp)
    st = mx.concatenate([h] * body.args.hc_count, axis=-1); mx.eval(st); streams[s] = st
caches = {s: model.make_cache() for s in seqs}
choosers = {}
at = 0; t00 = time.time()
for i, (layer, two) in enumerate(zip(layers, extras)):
    files = {p for p, k in where[i].values()}
    lazy = {}
    for p in files: lazy.update(mx.load(p))
    layer.mlp.switch_mlp.update(tree_unflatten([(name, lazy[k]) for name, (p, k) in where[i].items()]))
    for s in seqs:
        CUR["choose"] = chooser(s)            # a fresh cache for each layer and sequence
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
    if i % 13 == 0 or i == NL - 1: guard(f"layer {i} ({time.time()-t00:.0f}s)")

def head_(st):
    return model.language_model.lm_head(body.hyper_connection_mixer(st)).astype(mx.float32)[0]
res = {c: dict(nll=[], kl=[], agree=[], n=0) for c in names}; PER = {}
Ttot = sum(len(v) for v in ids.values())
for n in ids:
    Tn = len(ids[n]); tgt = mx.array(ids[n][1:])
    base = None
    order = [c for c in names if spec[c]["rule"] == "exact"] + [c for c in names if spec[c]["rule"] != "exact"]
    for c in order:
        lg = head_(streams[(n, c)]); lp = lg - mx.logsumexp(lg, axis=-1, keepdims=True); am = mx.argmax(lg, axis=-1)
        nll = -mx.take_along_axis(lp[:-1], tgt[:, None], axis=-1)[:, 0]
        if base is None:
            base = (lp, mx.exp(lp), am); mx.eval(*base)
        kl = (base[1] * (base[0] - lp)).sum(axis=-1)
        res[c]["nll"].append(np.array(nll)); res[c]["kl"].append(np.array(kl)[16:]); res[c]["agree"].append(np.array(am == base[2])[16:])
        PER[f"{n}|{c}"] = np.array(kl)
        PER[f"{n}|{c}|nll"] = np.array(nll)
        pr = mx.exp(lp); PER[f"{n}|{c}|maxp"] = np.array(mx.max(pr, axis=-1)); PER[f"{n}|{c}|imp"] = np.array(1 - (pr * pr).sum(axis=-1))
    del base; mx.clear_cache()
out = {}
exact = [c for c in names if spec[c]["rule"] == "exact"][0]
nll0 = np.concatenate(res[exact]["nll"])
print("name | reads per token | energy of the change per cell | log-loss increase (paired, +- one standard error) | same top token | KL", flush=True)
for c in names:
    nl = np.concatenate(res[c]["nll"]); d = nl - nll0
    o = dict(reads=sum(acc[(n, c)]["reads"] for n in ids) / Ttot, energy=sum(acc[(n, c)]["energy"] for n in ids) / Ttot / NL,
             dropped=sum(acc[(n, c)]["dropped"] for n in ids) / Ttot / NL, flagged=sum(acc[(n, c)]["flagged"] for n in ids) / Ttot, changed=sum(acc[(n, c)]["changed"] for n in ids) / Ttot / NL,
             dnll=float(d.mean()), se=float(d.std() / np.sqrt(len(d))), nll=float(nl.mean()), kl=float(np.concatenate(res[c]["kl"]).mean()), agree=float(np.concatenate(res[c]["agree"]).mean()))
    out[c] = o
    print(f"   {c:22s} | {o['reads']:6.1f} | {o['energy']:.4f} | {o['dnll']:+.4f} +- {o['se']:.4f} | {100*o['agree']:5.1f}% | {o['kl']:.4f} | dropped {o['dropped']:.2f} changed {o['changed']:.2f} flagged {100*o['flagged']:.0f}%", flush=True)
json.dump(out, open(os.environ.get("OUTJSON", OUT + "/soft3.json"), "w"), indent=1)
np.savez_compressed(os.environ.get("OUTJSON", OUT + "/soft3.json").replace(".json", "_kl.npz"), **PER)
guard("end")
