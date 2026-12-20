"""(units.py) Is the EXPERT the right page? Per input, a quarter of an expert's 512 hidden rows carry most of its output's
energy (trace3.py). A hidden row is a unit (one row of the gate and up projections, one column of the down projection,
2.7 KB). This asks whether the rows an input needs can be had as SMALLER PAGES than the whole expert:

  oracle   the r rows with the largest contribution for this input (needs the whole expert: an upper bound)
  static   the same r rows for every input: the rows with the largest mean contribution on other texts
  prev     the r rows that were largest at the expert's previous use in this text (static at its first use)
  recent   the r rows with the largest mean contribution over the expert's previous 4 uses in this text
  pages k  the expert's rows clustered into k pages by co-activation on other texts (spherical k-means); per input the
           pages with the most energy per row, up to r rows (the choice of pages is an oracle; the pages are not)
  random k the same with a random partition into k pages

Reported per layer: the share of the routed output's energy lost, sum over cells of |sum_k w_k (y_k' - y_k)|^2 over
sum |sum_k w_k y_k|^2, on held-out texts, with the model's own down projection. Contribution of row j = |h_j| * |d_j|.
Exact pass, a layer at a time (plan_eval.py's harness). Experts with under MINTR uses on the fitting texts keep all rows.
"""
import os, subprocess, sys, time, json, re, glob, struct
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten

sys.path.insert(0, "/Users/you/locals")
OUT = "/Users/you/locals/results/ssd-research"
BUILD = os.path.expanduser("~/models/Qwen4-35B-A3B-MLX-mixed-3-4bit")
K, E, H = 8, 256, 512
T = int(os.environ.get("T", "1024"))
SEL = [int(x) for x in os.environ.get("LAYERS", "2,8,14,20,26,32,37").split(",")]
RS = (51, 128, 256)
KS = (8, 32)
MINTR = 40
NTEXT = int(os.environ.get("NTEXT", "0"))
OUTJSON = os.environ.get("OUTJSON", OUT + "/units.json")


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
DATA = {}          # text -> (inds (T, 8), sc (T, 8), h (T, 8, 512)) for the layer being run


def feed(self, streams):
    mlp = self.mlp; sw = mlp.switch_mlp
    x, weights = self.mlp_hyper_connection(streams)
    gates = mx.softmax(mlp.gate(x).astype(mx.float32), axis=-1, precise=True)
    g = np.array(gates[0]).astype(np.float64)
    top = np.argsort(-g, axis=1)[:, :K]; w = np.take_along_axis(g, top, 1); w = w / w.sum(1, keepdims=True)
    inds = mx.array(top[None].astype(np.int32)); wts = mx.array(w[None].astype(np.float32)).astype(x.dtype)
    CUR["dtype"] = x.dtype
    if CUR["layer"] in SEL:
        xe = mx.expand_dims(x, (-2, -3))
        hh = nn.silu(sw.gate_proj(xe, inds).astype(mx.float32)) * sw.up_proj(xe, inds).astype(mx.float32)     # (1, T, 8, 1, 512)
        DATA[CUR["text"]] = (top.astype(np.int16), w.astype(np.float32), np.array(hh[0, :, :, 0, :]).astype(np.float32))
    y = (sw(x, inds) * wts[..., None]).sum(axis=-2)
    y = y + mx.sigmoid(mlp.shared_expert_gate(x)) * mlp.shared_expert(x)
    return self.mlp_hyper_connection.put(streams, y, weights)


qwen4_moe.DecoderLayer.feed = feed


def read(path, n=80000):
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
if NTEXT: ids = dict(list(ids.items())[:NTEXT])
names = list(ids)
TRAIN = set(names[0::2]); TEST = [n for n in names if n not in TRAIN]
print(f"{len(ids)} texts, {sum(len(v) for v in ids.values())} tokens; fitted on {sum(len(ids[n]) for n in TRAIN)} tokens, judged on {sum(len(ids[n]) for n in TEST)}", flush=True)

RES = {}
rng = np.random.default_rng(0)


def col_norms(sw):
    """|d_j| for every expert: (256, 512)."""
    dp = sw.down_proj; out = []
    for a in range(0, E, 32):
        kw = dict(group_size=dp.group_size, bits=dp.bits)
        try: W = mx.dequantize(dp.weight[a: a + 32], dp.scales[a: a + 32], dp.biases[a: a + 32], mode=dp.mode, **kw)
        except TypeError: W = mx.dequantize(dp.weight[a: a + 32], dp.scales[a: a + 32], dp.biases[a: a + 32], **kw)
        out.append(np.array(mx.sqrt((W.astype(mx.float32) ** 2).sum(axis=1))))       # (32, 512): over the 2048 outputs
        del W
    return np.concatenate(out, 0)


def kmeans(F, k, iters=20):
    """Spherical k-means of the rows of F (unit vectors). Returns labels."""
    n = F.shape[0]; C = F[rng.choice(n, k, replace=False)].copy()
    lab = np.zeros(n, np.int64)
    for _ in range(iters):
        lab = (F @ C.T).argmax(1)
        for c in range(k):
            m = lab == c
            if m.any():
                v = F[m].sum(0); C[c] = v / (np.linalg.norm(v) + 1e-12)
            else:
                C[c] = F[rng.integers(n)]
    return lab


def topmask(c, r):
    """(n, 512) bool: the r largest of each row of c."""
    idx = np.argpartition(-c, r - 1, axis=1)[:, :r]
    m = np.zeros(c.shape, bool); np.put_along_axis(m, idx, True, axis=1); return m


def pagemask(c, lab, k, r):
    """Pages by energy per row, added while the rows chosen stay within r (at least one page)."""
    M = np.zeros((H, k), np.float32); M[np.arange(H), lab] = 1.0; size = M.sum(0)
    en = (c * c) @ M; dens = en / np.maximum(size, 1)
    order = np.argsort(-dens, axis=1); cs = np.cumsum(size[order], axis=1)
    take = cs <= r; take[:, 0] = True
    sel = np.zeros((c.shape[0], k), bool); np.put_along_axis(sel, order, take, axis=1)
    return (sel.astype(np.float32) @ M.T) > 0


def analyse(i, sw):
    t1 = time.time()
    nrm = col_norms(sw)                                                       # (256, 512)
    # contributions per use, grouped by expert
    tr = {e: [] for e in range(E)}
    for n in TRAIN:
        inds, sc, h = DATA[n]
        c = np.abs(h) * nrm[inds]                                             # (T, 8, 512)
        fi = inds.reshape(-1); fc = c.reshape(-1, H)
        for e in np.unique(fi): tr[int(e)].append(fc[fi == e])
    stat = {}; pages = {}; rpages = {}; fitted = np.zeros(E, bool)
    for e in range(E):
        if not tr[e]: continue
        c = np.concatenate(tr[e], 0)
        if c.shape[0] < MINTR: continue
        fitted[e] = True
        stat[e] = np.argsort(-(c * c).mean(0))                                # rows by mean energy
        F = c / (np.linalg.norm(c, axis=1, keepdims=True) + 1e-12)            # each use has unit energy
        F = F.T; F = F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-12)   # (512, uses) unit rows
        for k in KS:
            pages[(e, k)] = kmeans(F, k)
            rpages[(e, k)] = rng.permutation(H) % k
    variants = ["oracle", "static", "prev", "recent"] + [f"pages{k}" for k in KS] + [f"random{k}" for k in KS]
    err = {(v, r): 0.0 for v in variants for r in RS}; rows_used = {(v, r): 0.0 for v in variants for r in RS}
    tot = 0.0; totfit = 0.0; uses = 0; uses_fit = 0
    dp = sw.down_proj
    for n in TEST:
        inds, sc, h = DATA[n]; Tn = inds.shape[0]
        c = np.abs(h) * nrm[inds]
        masks = {key: np.ones((Tn, K, H), bool) for key in err}
        fi = inds.reshape(-1).astype(np.int64); fc = c.reshape(-1, H)
        uses += fi.size
        for e in np.unique(fi):
            e = int(e)
            if not fitted[e]: continue
            sel = np.nonzero(fi == e)[0]; ce = fc[sel]; uses_fit += len(sel)       # in time order within the text
            for r in RS:
                om = topmask(ce, r)
                sm = np.zeros(H, bool); sm[stat[e][:r]] = True
                pm = np.vstack([sm[None], om[:-1]])
                csum = np.cumsum(np.vstack([np.zeros((1, H)), ce * ce]), axis=0)
                lo = np.maximum(np.arange(len(sel)) - 4, 0)
                rec = csum[np.arange(len(sel))] - csum[lo]                         # energy over the previous <= 4 uses
                rm = topmask(rec, r); rm[0] = sm
                for v, m in (("oracle", om), ("static", np.broadcast_to(sm, om.shape)), ("prev", pm), ("recent", rm)):
                    masks[(v, r)].reshape(-1, H)[sel] = m
                for k in KS:
                    masks[(f"pages{k}", r)].reshape(-1, H)[sel] = pagemask(ce, pages[(e, k)], k, r)
                    masks[(f"random{k}", r)].reshape(-1, H)[sel] = pagemask(ce, rpages[(e, k)], k, r)
        ind_m = mx.array(inds[None].astype(np.int32)); hm = mx.array(h[None, :, :, None, :])
        scm = mx.array(sc[None])[..., None]
        y = dp(hm.astype(CUR["dtype"]), ind_m).squeeze(-2).astype(mx.float32)       # (1, T, 8, 2048)
        Y = (y * scm).sum(axis=-2); tot += float((Y * Y).sum().item())
        fitm = fitted[inds]                                                        # (T, 8)
        totfit += float((((y * scm) ** 2).sum(axis=-1)[0] * mx.array(fitm.astype(np.float32))).sum().item())
        for key, m in masks.items():
            yr = dp((hm * mx.array(m[None, :, :, None, :].astype(np.float32))).astype(CUR["dtype"]), ind_m).squeeze(-2).astype(mx.float32)
            d = ((yr - y) * scm).sum(axis=-2)
            err[key] += float((d * d).sum().item())
            rows_used[key] += float(m[fitm].sum())
        del y, Y; mx.clear_cache()
    RES[i] = dict(fitted_experts=int(fitted.sum()), share_of_uses_fitted=uses_fit / max(uses, 1),
                  lost={f"{v}|{r}": err[(v, r)] / totfit for v in variants for r in RS}, fitted_share_of_energy=totfit / tot,
                  rows={f"{v}|{r}": rows_used[(v, r)] / max(uses_fit, 1) for v in variants for r in RS})
    print(f"layer {i}: {int(fitted.sum())} experts fitted, {100*uses_fit/max(uses,1):.0f}% of held-out uses ({time.time()-t1:.0f}s). Share of those experts' output energy lost (mean rows read per expert):", flush=True)
    for v in variants:
        print(f"   {v:9s} " + "   ".join(f"r {r}: {100*err[(v, r)]/totfit:5.1f}% ({rows_used[(v, r)]/max(uses_fit,1):5.0f})" for r in RS), flush=True)
    json.dump(RES, open(OUTJSON, "w"), indent=1)


extras = body.extras()
streams = {}
for n in ids:
    hh = body.embed_tokens(mx.array([ids[n]])); st = mx.concatenate([hh] * NHC, axis=-1); mx.eval(st); streams[n] = st
caches = {n: model.make_cache() for n in ids}
at = 0; t00 = time.time()
for i, (layer, two) in enumerate(zip(layers, extras)):
    if i > max(SEL): break
    files = {p for p, k in where[i].values()}
    lazy = {}
    for p in files: lazy.update(mx.load(p))
    layer.mlp.switch_mlp.update(tree_unflatten([(name, lazy[k]) for name, (p, k) in where[i].items()]))
    CUR["layer"] = i; DATA.clear()
    for n in ids:
        CUR["text"] = n
        cache = caches[n]; own = cache[at]; extra = cache[at + 1] if two else None
        out = layer(streams[n], mx.array([ids[n]]), own, extra)
        mx.eval(out); streams[n] = out
        cache[at] = None
        if two: cache[at + 1] = None
    at += 2 if two else 1
    if i in SEL:
        analyse(i, layer.mlp.switch_mlp)
        guard(f"layer {i} ({time.time()-t00:.0f}s)")
    lazy = {}
    for p in files: lazy.update(mx.load(p))
    layer.mlp.switch_mlp.update(tree_unflatten([(name, lazy[k]) for name, (p, k) in where[i].items()]))
    del lazy; mx.clear_cache(); evict(files)
guard("end")
