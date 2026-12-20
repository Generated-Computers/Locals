"""(plan_eval.py) A skip schedule planned WITH foresight (from the exact routing of the whole text), run on the model.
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
T = int(os.environ.get("T", "512")); CAP = int(os.environ.get("CAP", "26"))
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

GATES = {}            # (text, layer) -> (T, 256) probabilities of the exact pass
PLAN = {}             # (text, mu) -> list over layers of (T, 256) bool: in memory at that token
spec = {}
acc = {}

def chooser(seq):
    n, name = seq; cfg = spec[name]; rule = cfg["rule"]; xv = float(cfg.get("x", 0.0)); i = CUR["layer"]
    lru = OrderedDict(); st = acc.setdefault(seq, dict(reads=0, energy=0.0, extra=0))
    mem = PLAN[(n, cfg["mu"])][i] if rule == "plan" else None
    def choose(g):
        Tn = g.shape[0]; out = np.zeros((Tn, K), np.int64); wt = np.zeros((Tn, K))
        if rule == "exact": GATES[(n, i)] = g.astype(np.float32)
        true = np.argsort(-g, axis=1)[:, :K]
        for t in range(Tn):
            tr = true[t]; w = g[t, tr]; w = w / w.sum()
            if rule == "bias":
                sc = np.log(np.maximum(g[t], 1e-30))
                if lru and xv: sc[list(lru.keys())] += xv
                use = np.argsort(-sc)[:K]; wu = g[t, use]; wu = wu / wu.sum()
                fetch = [e for e in use.tolist() if e not in lru]
            elif rule == "plan":
                keep = mem[t, tr].copy()
                if not keep.any(): keep[0] = True; st["extra"] += 1
                use = tr; wu = np.where(keep, w, 0.0); fetch = []
            else:
                keep = np.array([(e in lru) or rule == "exact" or w[j] >= xv for j, e in enumerate(tr.tolist())])
                if not keep.any(): keep[0] = True
                use = tr; wu = np.where(keep, w, 0.0)
                fetch = [e for j, e in enumerate(tr.tolist()) if keep[j] and e not in lru]
            d = dict(zip(tr.tolist(), w.tolist())); e2 = 0.0
            for e, v in zip(use.tolist(), wu.tolist()): e2 += (d.pop(e, 0.0) - v) ** 2
            e2 += sum(v * v for v in d.values()); st["energy"] += e2 / float((w * w).sum())
            for e, v in zip(use.tolist(), wu.tolist()):
                if e in lru and v > 0: lru.move_to_end(e)
            for e in fetch: st["reads"] += 1; lru[e] = 1
            while len(lru) > CAP: lru.popitem(last=False)
            out[t] = use; wt[t] = wu
        return out, wt
    return choose

extras = body.extras()
def sweep(names):
    seqs = [(n, c) for n in ids for c in names]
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
        CUR["layer"] = i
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
        if i % 13 == 0 or i == NL - 1: guard(f"layer {i} ({time.time()-t00:.0f}s)")
    return streams

# ---- pass 1: the exact model; its routing is what the planner sees
spec["exact"] = {"rule": "exact"}
S = sweep(["exact"])

if os.environ.get("STAGE1ONLY"):
    sv = {}
    for n in ids:
        g = np.stack([GATES[(n, i)] for i in range(NL)], axis=1).astype(np.float64)      # (T, NL, 256)
        top = np.argsort(-g, axis=-1)[..., :K]; w = np.take_along_axis(g, top, -1); w = w / w.sum(-1, keepdims=True)
        sv[n + "/top"] = top.astype(np.int16); sv[n + "/w"] = w.astype(np.float32)
    np.savez_compressed(OUT + "/plan_uses.npz", **sv); print("saved uses", flush=True); sys.exit(0)

# ---- the planner: per text and layer, a two-state shortest path per expert (prices nu, mu), then a hard capacity
def plan_layer(g, nu, mu):
    """g (T, 256) probabilities. Returns (memory (T, 256) bool, reads, energy)."""
    Tn = g.shape[0]
    top = np.argsort(-g, axis=1)[:, :K]; w = np.take_along_axis(g, top, 1); w = w / w.sum(1, keepdims=True); p = w * w / (w * w).sum(1, keepdims=True)
    uses = {}
    for t in range(Tn):
        for j in range(K): uses.setdefault(int(top[t, j]), []).append((t, float(p[t, j])))
    applied = {}       # expert -> list of (t, held_to_next_applied)
    energy = 0.0
    for e, us in uses.items():
        r = len(us); a = np.zeros(r); b = np.zeros(r); pa = np.zeros(r, np.int8); pb = np.zeros(r, np.int8)
        a[0] = 1.0; b[0] = mu * us[0][1]
        for i in range(1, r):
            gp = us[i][0] - us[i - 1][0]; c_aa = a[i - 1] + min(nu * gp, 1.0); c_ba = b[i - 1] + 1.0
            if c_aa <= c_ba: a[i] = c_aa; pa[i] = 0
            else: a[i] = c_ba; pa[i] = 1
            if a[i - 1] <= b[i - 1]: b[i] = a[i - 1] + mu * us[i][1]; pb[i] = 0
            else: b[i] = b[i - 1] + mu * us[i][1]; pb[i] = 1
        st = 0 if a[-1] <= b[-1] else 1; path = [0] * r
        for i in range(r - 1, -1, -1):
            path[i] = st
            if i > 0: st = int(pa[i]) if st == 0 else int(pb[i])
        lst = []
        for i in range(r):
            if path[i] == 0:
                held = (i + 1 < r and path[i + 1] == 0 and nu * (us[i + 1][0] - us[i][0]) <= 1.0)
                lst.append((us[i][0], held))
            else: energy += us[i][1]
        if lst: applied[e] = lst
    # hard capacity: at each token fetch what is planned and absent; keep what is planned to be held; if over, evict the held item needed latest
    ev = [[] for _ in range(Tn)]
    for e, lst in applied.items():
        for i, (t, held) in enumerate(lst):
            nxt = lst[i + 1][0] if i + 1 < len(lst) else 10**9
            ev[t].append((e, held, nxt))
    mem = {}; out = np.zeros((Tn, E), bool); reads = 0
    for t in range(Tn):
        now = set()
        for e, held, nxt in ev[t]:
            if e not in mem: reads += 1
            mem[e] = nxt if held else -1; now.add(e)
        while len(mem) > CAP:
            cand = [(v, e) for e, v in mem.items() if e not in now]
            if not cand: break
            del mem[max(cand)[1]]
        out[t, list(mem.keys())] = True
        for e in [e for e, v in mem.items() if v == -1]: del mem[e]
    return out, reads, energy

print("planning ...", flush=True)
for mu in MUS:
    best = None
    for nu in NUS:
        tot_r = tot_e = 0.0; plans = {}
        for n in ids:
            pl = []
            for i in range(NL):
                m, r, e = plan_layer(GATES[(n, i)].astype(np.float64), nu, mu); pl.append(m); tot_r += r; tot_e += e
            plans[n] = pl
        val = tot_r + mu * tot_e
        if best is None or val < best[0]: best = (val, nu, tot_r, tot_e, plans)
    val, nu, tot_r, tot_e, plans = best
    for n in ids: PLAN[(n, mu)] = plans[n]
    spec[f"plan_mu{mu:g}"] = {"rule": "plan", "mu": mu, "nu": nu, "reads": tot_r / Ttot, "energy": tot_e / Ttot / NL}
    print(f"   mu {mu:g}: best nu {nu}: planned reads per token {tot_r/Ttot:.1f}, energy skipped per cell {tot_e/Ttot/NL:.3f}", flush=True)

# ---- pass 2: the planned schedules and rules without foresight, on the model
for th in (0.11, 0.12, 0.14): spec[f"skip_theta_{th}"] = {"rule": "drop", "x": th}
for b in (0.5, 1.0): spec[f"bias_{b}"] = {"rule": "bias", "x": b}
names2 = [c for c in spec if c != "exact"]
S2 = sweep(names2)

def head_(st):
    return model.language_model.lm_head(body.hyper_connection_mixer(st)).astype(mx.float32)[0]
PER = {}; out = {}
rows = {c: dict(d=[], kl=[], agree=[], lens=[], sums=[]) for c in names2}
for n in ids:
    tgt = mx.array(ids[n][1:])
    lg = head_(S[(n, "exact")]); blp = lg - mx.logsumexp(lg, axis=-1, keepdims=True); bp = mx.exp(blp); bam = mx.argmax(lg, axis=-1)
    bn = -mx.take_along_axis(blp[:-1], tgt[:, None], axis=-1)[:, 0]; mx.eval(blp, bp, bam, bn)
    for c in names2:
        lg = head_(S2[(n, c)]); lp = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
        nl = -mx.take_along_axis(lp[:-1], tgt[:, None], axis=-1)[:, 0]; d = np.array(nl - bn)
        kl = np.array((bp * (blp - lp)).sum(axis=-1)); ag = np.array(mx.argmax(lg, axis=-1) == bam)
        rows[c]["d"].append(d); rows[c]["kl"].append(kl[16:]); rows[c]["agree"].append(ag[16:]); rows[c]["lens"].append(len(d)); rows[c]["sums"].append(d.sum())
        PER[f"{n}|{c}|dnll"] = d; PER[f"{n}|{c}|kl"] = kl
    del blp, bp; mx.clear_cache()
print("name | reads per token | energy per cell (run) | log-loss increase +- SE over texts | KL | same top token", flush=True)
for c in names2:
    sums = np.array(rows[c]["sums"]); lens = np.array(rows[c]["lens"]); m = sums.sum() / lens.sum()
    se = np.sqrt(len(lens) / (len(lens) - 1) * ((sums - m * lens) ** 2).sum()) / lens.sum()
    if spec[c]["rule"] == "plan":
        reads = spec[c]["reads"] + sum(acc[(n, c)]["extra"] for n in ids) / Ttot
    else: reads = sum(acc[(n, c)]["reads"] for n in ids) / Ttot
    en = sum(acc[(n, c)]["energy"] for n in ids) / Ttot / NL
    out[c] = dict(reads=reads, energy=en, dnll=float(m), se=float(se), kl=float(np.concatenate(rows[c]["kl"]).mean()), agree=float(np.concatenate(rows[c]["agree"]).mean()), spec={k: v for k, v in spec[c].items()})
    print(f"   {c:18s} | {reads:6.1f} | {en:.3f} | {m:+.4f} +- {se:.4f} | {out[c]['kl']:.4f} | {100*out[c]['agree']:.1f}%", flush=True)
json.dump(out, open(OUT + "/plan_eval.json", "w"), indent=1)
np.savez_compressed(OUT + "/plan_eval_per.npz", **PER)
guard("end")
