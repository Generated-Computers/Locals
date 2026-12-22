"""(late.py) LATE DELIVERY: the token never waits for the SSD. An absent expert that the rule decides to read is applied
to the input it was asked for (layer l's mixed streams, saved), and its output is added to the streams LATER, when its
bytes have arrived: d layers late, or at the end of the token. Layers between ran without it. No prediction is used.

Every pass goes through the real model a layer at a time on text read with its true tokens (plan_eval.py's harness:
dense weights resident, each layer's experts loaded when the layer runs). Memory of experts per layer: ra_policy.py's
LayerMemory (CAP experts, read iff mu * p > 1, LRU eviction; mu = inf reads every absent expert).

Arms (SPEC, a JSON file: name -> {mu, mode, ...}); mode is what happens to an expert that is READ at this cell:
  exact   everything in memory (reference)
  block   the token waits for it: applied now (the rule as measured before)
  fixed   added d layers late: layers l+1 .. l+d do not see it ("d": 1, 2, ...)
  end     added after the last layer
  never   not applied at this token at all (it is in memory for later tokens)
  queue   one read channel: a read asked for at layer l starts when the channel is free, takes phi (+ lam if the
          channel was idle), and its output is added at the first layer that starts after it is done; reads still
          running when the last layer ends are waited for and added at the end ("phi", "lam" in ms; "drop": true =
          do not wait, such reads are lost for this token).
  mix     THE MIXED RULE (section 15.3): an absent expert with mu_block * p > 1 is waited for; any other absent
          expert with mu * p > 1 is read without waiting if the channel can start it within "admit" ms of the layer's
          experts starting, and skipped otherwise; its output is added at the first layer that starts after its read
          is done, on a per-token timeline (waited reads first, a running read is not interrupted, the reads still
          running after the last layer are waited for). "apply": false = the unwaited reads only fill memory.
  With "mu_block" on a fixed / end / never / queue arm, reads with mu_block * p > 1 are waited for and the mode
  applies to the others (their time is then counted as if they fitted in the channel's idle time).
  Optional "from": only layers >= from are late (earlier layers block); "until": only layers < until are late.
TEXTSET=gen reads the 16 generated answers of ra_genset.npz instead of the 21 texts, counted from the first generated
token. CAP = experts kept per layer (26). SPEC may list several files; the first must hold the arm "exact".
Time per token (model): layer step TAU = 0.325 ms; block: 40 TAU + reads * phi + lam * (cells with a read);
queue: max(40 TAU, when the channel is done).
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
SPECS = [json.load(open(p)) for p in os.environ["SPEC"].split(",")]
OUTJSON = os.environ.get("OUTJSON", OUT + "/late.json")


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


def feed(self, streams):
    """The layer's experts: those applied now go into the streams; those delivered late are kept, with the layer's own
    weights into the streams, under the layer at whose start they are added (NL = after the last layer)."""
    mlp = self.mlp
    x, weights = self.mlp_hyper_connection(streams)
    gates = mx.softmax(mlp.gate(x).astype(mx.float32), axis=-1, precise=True)
    inds, wnow, wlate, target = CUR["choose"](np.array(gates[0]).astype(np.float64))
    ys = mlp.switch_mlp(x, mx.array(inds[None].astype(np.int32)))                     # (1, T, 8, D)
    mx.eval(ys)
    y = (ys * mx.array(wnow[None].astype(np.float32)).astype(x.dtype)[..., None]).sum(axis=-2)
    y = y + mx.sigmoid(mlp.shared_expert_gate(x)) * mlp.shared_expert(x)
    out = self.mlp_hyper_connection.put(streams, y, weights)
    if wlate is not None and wlate.any() and CUR.get("timed"):
        ti, ji = np.nonzero(wlate > 0)                                # one entry per late expert, with the time its read is done
        yl = ys[0][mx.array(ti.astype(np.int32)), mx.array(ji.astype(np.int32))] * mx.array(wlate[ti, ji].astype(np.float32)).astype(x.dtype)[:, None]
        wr = weights[0][mx.array(ti.astype(np.int32))]
        mx.eval(yl, wr)
        CUR["pend"].setdefault("timed", []).append((ti, target[ti, ji].astype(np.float64), np.full(len(ti), CUR["layer"]), yl, wr))
    elif wlate is not None and wlate.any():
        pend = CUR["pend"]
        for L2 in np.unique(target[wlate > 0]).tolist():
            m = np.where(target == L2, wlate, 0.0)
            rows = np.nonzero(m.any(axis=1))[0]
            r = mx.array(rows.astype(np.int32))
            yl = (ys[0][r] * mx.array(m[rows].astype(np.float32)).astype(x.dtype)[..., None]).sum(axis=-2)   # (r, D)
            wr = weights[0][r]
            mx.eval(yl, wr)
            if L2 >= NL:                                  # after the last layer: one running sum in stream space
                add = mx.zeros((x.shape[1], NHC, yl.shape[-1]), dtype=mx.float32) if NL not in pend else pend[NL]
                add = add.at[r].add(yl.astype(mx.float32)[:, None, :] * wr.astype(mx.float32)[:, :, None]); mx.eval(add); pend[NL] = add
            else:
                pend.setdefault(int(L2), []).append((r, yl, wr))
    return out


qwen4_moe.DecoderLayer.feed = feed


def deliver(st, items):
    """The streams with the late outputs due now added, each by the weights of the layer that asked for it."""
    Tn = st.shape[1]; D = st.shape[-1] // NHC
    if not isinstance(items, list):
        return (st.astype(mx.float32) + items.reshape(1, Tn, NHC * D)).astype(st.dtype)
    add = mx.zeros((Tn, NHC, D), dtype=mx.float32)
    for r, yl, wr in items:
        add = add.at[r].add(yl.astype(mx.float32)[:, None, :] * wr.astype(mx.float32)[:, :, None])
    return (st.astype(mx.float32) + add.reshape(1, Tn, NHC * D)).astype(st.dtype)


def deliver_timed(st, chunks, tl, layer, stats, final=False, start=0):
    """Late outputs whose reads were done when this layer started (tl: per token, ms) go into the streams; the rest wait."""
    keep = []; items = []
    for rows, done, lay, yl, wr in chunks:
        m = np.ones(len(rows), bool) if final else done <= tl[rows] + 1e-9
        if m.any():
            sel = mx.array(np.nonzero(m)[0].astype(np.int32)); items.append((mx.array(rows[m].astype(np.int32)), yl[sel], wr[sel]))
            c = m & (rows >= start)
            stats["late_layers"] += float((layer - lay[c] - 1).sum()); stats["at_end"] += int(c.sum()) if final else 0
        if (~m).any():
            sel = mx.array(np.nonzero(~m)[0].astype(np.int32)); a = yl[sel]; b = wr[sel]; mx.eval(a, b); keep.append((rows[~m], done[~m], lay[~m], a, b))
    return (deliver(st, items) if items else st), keep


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
START = {n: 0 for n in ids}
if os.environ.get("TEXTSET") == "gen":            # the 16 answers the exact model generated (ra_genset.npz): counted from the first generated token
    Z = np.load(OUT + "/ra_genset.npz")
    ids = {n: [int(v) for v in Z[n + "/ids"]] for n in sorted({k.split("/")[0] for k in Z.files})}
    START = {n: max(int(Z[n + "/P"]) - 1, 0) for n in ids}
if NTEXT: ids = dict(list(ids.items())[:NTEXT])
Ttot = sum(len(v) - START[n] for n, v in ids.items())
print(f"{len(ids)} texts, {sum(len(v) for v in ids.values())} tokens, {Ttot} counted", flush=True)

spec = {}
FLAGS = {}; FEATS = {}; PERPOS = {}
FEAT = [int(v) for v in os.environ.get("FEAT", "").split(",") if v]; SAVEPOS = os.environ.get("SAVEPOS")
acc = {}
QFREE = {}


def chooser(seq):
    n, name = seq; cfg = spec[name]; mode = cfg["mode"]; i = CUR["layer"]
    mu = INF if cfg.get("mu", "inf") == "inf" else float(cfg["mu"])
    lm = LayerMemory(CAP, mu)
    st = acc.setdefault(seq, dict(reads=0, energy=0.0, late_e=0.0, late_n=0, late_layers=0.0, at_end=0, lost=0, lost_e=0.0, cells_read=0, time=0.0, blocked=0, cells_blocked=0))
    mub = float(cfg["mu_block"]) if "mu_block" in cfg else None      # reads with mu_block * p > 1 are waited for; the other reads are late
    late_here = mode not in ("exact", "block") and cfg.get("from", 0) <= i < cfg.get("until", NL)
    phi = float(cfg.get("phi", 0.34)); lam = float(cfg.get("lam", 0.0)); d = int(cfg.get("d", 0)); drop = bool(cfg.get("drop", False))

    def choose(g):
        Tn = g.shape[0]
        top = np.argsort(-g, axis=1)[:, :K]; w = np.take_along_axis(g, top, 1); w = w / w.sum(1, keepdims=True)
        p = w * w / (w * w).sum(1, keepdims=True)
        if mode == "exact":
            return top, w, None, None
        wnow = np.zeros((Tn, K)); wlate = np.zeros((Tn, K)); target = np.full((Tn, K), -1, np.int64)
        free = QFREE.setdefault(seq, np.zeros(Tn))
        tissue = (i + ISSUE) * TAU
        s0 = START[n]; r0 = 0; e0 = 0.0
        fl = None
        if "flags" in cfg:                         # a flag per position: flagged positions use mu_hi from layer flag_from on
            fl = FLAGS.setdefault(cfg["flags"], np.load(OUT + "/" + cfg["flags"]))[n]; hi = INF if cfg["mu_hi"] == "inf" else float(cfg["mu_hi"]); lf = int(cfg.get("flag_from", 0))
        for t in range(Tn):
            if fl is not None: lm.mu = hi if (fl[t] and i >= lf) else mu
            if t == s0: r0 = lm.reads; e0 = lm.energy
            tr = top[t].tolist(); pt = p[t]
            keep, _, fetched = lm.step(tr, pt.tolist())
            fe = {e for e, _ in fetched}
            rd = [j for j in range(K) if keep[j] and tr[j] in fe]
            for j in range(K):
                if keep[j] and tr[j] not in fe: wnow[t, j] = w[t, j]
            if not rd: continue
            st["cells_read"] += int(t >= s0)
            if not late_here:
                for j in rd: wnow[t, j] = w[t, j]
                continue
            if mub is not None:
                blk = [j for j in rd if mub * pt[j] > 1.0]
                for j in blk: wnow[t, j] = w[t, j]
                st["blocked"] += len(blk); st["cells_blocked"] += int(bool(blk))
                rd = [j for j in rd if mub * pt[j] <= 1.0]
                if not rd: continue
            if mode == "never":
                for j in rd: st["lost"] += 1; st["lost_e"] += pt[j]
                continue
            for j in sorted(rd, key=lambda j: -pt[j]):
                if mode == "fixed": L2 = min(i + d + 1, NL)
                elif mode == "end": L2 = NL
                else:
                    idle = free[t] <= tissue
                    done = max(free[t], tissue) + (lam if idle else 0.0) + phi; free[t] = done
                    L2 = min(max(int(np.ceil(done / TAU - 1e-9)), i + 1), NL)
                    if L2 >= NL and drop:
                        st["lost"] += 1; st["lost_e"] += pt[j]; continue
                wlate[t, j] = w[t, j]; target[t, j] = L2
                st["late_n"] += 1; st["late_e"] += pt[j]; st["late_layers"] += L2 - i - 1; st["at_end"] += int(L2 >= NL)
        st["reads"] += lm.reads - r0; st["energy"] += lm.energy - e0
        if i == NL - 1:
            if mode == "queue" and not drop: st["time"] += float(np.maximum(NL * TAU, free).sum())
            elif mode == "queue": st["time"] += Tn * NL * TAU
        return top, wnow, wlate, target
    return choose


TL = {}; CH = {}; FILLN = {}
from collections import OrderedDict


def chooser_mix(seq):
    """Wait for an absent expert when mu_block * p > 1; read the others (mu * p > 1) without waiting, if the channel can
    start them within `admit` ms of the layer's experts starting; skip the rest. One read channel per token's timeline:
    tl = when the layer starts, ch = when the channel is free. Reads waited for go first; a read already running is
    not interrupted."""
    n, name = seq; cfg = spec[name]; i = CUR["layer"]
    mub = INF if cfg["mu_block"] == "inf" else float(cfg["mu_block"]); mul = INF if cfg.get("mu", "inf") == "inf" else float(cfg["mu"])
    phi = float(cfg.get("phi", 0.34)); lam = float(cfg.get("lam", 0.0)); admit = float(cfg.get("admit", 1e9))
    apply = bool(cfg.get("apply", True))          # False: the unwaited reads only fill memory for later tokens; their outputs are not added
    st = acc.setdefault(seq, dict(reads=0, energy=0.0, late_e=0.0, late_n=0, late_layers=0.0, at_end=0, lost=0, lost_e=0.0, cells_read=0, time=0.0, blocked=0, cells_blocked=0))
    mem = OrderedDict()

    def choose(g):
        Tn = g.shape[0]
        top = np.argsort(-g, axis=1)[:, :K]; w = np.take_along_axis(g, top, 1); w = w / w.sum(1, keepdims=True)
        p = w * w / (w * w).sum(1, keepdims=True)
        wnow = np.zeros((Tn, K)); wlate = np.zeros((Tn, K)); done = np.zeros((Tn, K))
        tl = TL.setdefault(seq, np.zeros(Tn)); ch = CH.setdefault(seq, np.zeros(Tn))
        s0 = START[n]
        for t in range(Tn):
            tr = top[t].tolist(); pt = p[t]; cnt = int(t >= s0)
            blk = []; late = []; skipped = []; anyp = False
            for j in np.argsort(-pt).tolist():
                e = tr[j]
                if e in mem: wnow[t, j] = w[t, j]; mem.move_to_end(e); anyp = True
                elif mub * pt[j] > 1.0: blk.append(j)
                elif mul * pt[j] > 1.0: late.append(j)
                else: skipped.append(j)
            if not anyp and not blk:                                   # nothing to apply now: wait for the most important one
                j = int(np.argmax(pt))
                if j in late: late.remove(j)
                else: skipped.remove(j)
                blk.append(j)
            r = tl[t] + ISSUE * TAU; moe = r
            if blk:
                idle = ch[t] < r - 1e-9
                moe = max(ch[t], r) + (lam if idle else 0.0) + len(blk) * phi; ch[t] = moe
                st["blocked"] += len(blk) * cnt; st["cells_blocked"] += cnt
                for j in blk: wnow[t, j] = w[t, j]
            fetch = [tr[j] for j in blk]
            for j in late:
                s0 = max(ch[t], moe)
                if s0 - moe > admit: skipped.append(j); continue
                dn = s0 + (lam if ch[t] < moe - 1e-9 else 0.0) + phi; ch[t] = dn
                fetch.append(tr[j])
                if apply: wlate[t, j] = w[t, j]; done[t, j] = dn; st["late_n"] += cnt; st["late_e"] += pt[j] * cnt
                else: st["lost"] += cnt; st["lost_e"] += pt[j] * cnt
            for j in skipped: st["energy"] += pt[j] * cnt
            tl[t] = moe + (1.0 - ISSUE) * TAU
            for e in fetch: mem[e] = 1
            st["reads"] += len(fetch) * cnt
            while len(mem) > CAP:
                for e in mem:
                    if e not in tr:
                        del mem[e]; break
                else: break
        return top, wnow, wlate, done
    return choose


def chooser_rs(seq):
    """REPLACE / SKIP / ADMIT, all in closed form. The router's log-scores of the experts in memory are raised by beta and
    the 8 best are used (an absent expert is so replaced by one in memory unless it leads by more than beta). An absent
    expert that still makes the 8 is: deferred, if "adm" > 0 and it was not asked for in the last adm tokens (it is then
    barred at this cell and the next best takes its place: admission on the second request); skipped, if mu * p <= 1
    (its weight is dropped); otherwise read and waited for."""
    n, name = seq; cfg = spec[name]; i = CUR["layer"]
    beta = float(cfg.get("beta", 0.0)); mu = INF if cfg.get("mu", "inf") == "inf" else float(cfg["mu"]); adm = int(cfg.get("adm", 0))
    st = acc.setdefault(seq, dict(reads=0, energy=0.0, late_e=0.0, late_n=0, late_layers=0.0, at_end=0, lost=0, lost_e=0.0, cells_read=0, time=0.0, blocked=0, cells_blocked=0))
    mem = OrderedDict(); lastreq = {}
    fill = int(cfg.get("fill", 0))                # up to this many experts a token are read behind the computation: the ones the
                                                  # router wanted and did not get (replaced or skipped); in memory from the next token on

    def choose(g):
        Tn = g.shape[0]; sc = np.log(np.maximum(g, 1e-30)); s0 = START[n]
        used_fill = FILLN.setdefault(seq, np.zeros(Tn, np.int64)); true8 = np.argsort(-g, axis=1)[:, :K]
        out = np.zeros((Tn, K), np.int64); wt = np.zeros((Tn, K))
        for t in range(Tn):
            s = sc[t].copy()
            if mem and beta: s[list(mem.keys())] += beta
            for _ in range(4):
                use = np.argsort(-s)[:K].tolist()
                if not adm: break
                bar = [e for e in use if e not in mem and t - lastreq.get(e, -10**9) > adm]
                for e in use:
                    if e not in mem: lastreq[e] = t
                if not bar or not mem: break
                s[bar] = -1e30
            wu = g[t, use]; wu = wu / wu.sum(); pp = wu * wu / (wu * wu).sum()
            fetch = []; anyk = False
            for j, e in enumerate(use):
                if e in mem: mem.move_to_end(e); anyk = True
                elif mu * pp[j] > 1.0: fetch.append(e); anyk = True
                else:
                    if t >= s0: st["energy"] += pp[j]
                    wu[j] = 0.0
            if not anyk:
                j = int(np.argmax(pp)); fetch.append(use[j]); wu[j] = g[t, use[j]] / g[t, use].sum()
            for e in fetch: mem[e] = 1
            if t >= s0: st["reads"] += len(fetch); st["cells_read"] += int(bool(fetch))
            if fill:
                ok = ((i + 1) * fill) // NL > (i * fill) // NL       # the token's budget spread evenly over the layers, one a cell
                for e in (true8[t].tolist() if ok else []):       # most wanted first
                    if used_fill[t] > (i * fill) // NL: break
                    if e not in mem:
                        mem[e] = 1; used_fill[t] += 1
                        if t >= s0: st["late_n"] += 1
            while len(mem) > CAP:
                for e in mem:
                    if e not in use:
                        del mem[e]; break
                else: break
            out[t] = use; wt[t] = wu
        return out, wt, None, None
    return choose


extras = body.extras()


def sweep(names):
    seqs = [(n, c) for n in ids for c in names]
    streams = {}; PEND = {s: {} for s in seqs}
    for s in seqs:
        inp = mx.array([ids[s[0]]]); h = body.embed_tokens(inp)
        st = mx.concatenate([h] * NHC, axis=-1); mx.eval(st); streams[s] = st
    caches = {s: model.make_cache() for s in seqs}
    at = 0; t00 = time.time()
    for i, (layer, two) in enumerate(zip(layers, extras)):
        files = {p for p, k in where[i].values()}
        lazy = {}
        for p in files: lazy.update(mx.load(p))
        layer.mlp.switch_mlp.update(tree_unflatten([(name, lazy[k]) for name, (p, k) in where[i].items()]))
        CUR["layer"] = i
        for s in seqs:
            due = PEND[s].pop(i, None)
            if due: streams[s] = deliver(streams[s], due)
            mix = spec[s[1]]["mode"] == "mix"
            if mix and PEND[s].get("timed"):
                streams[s], PEND[s]["timed"] = deliver_timed(streams[s], PEND[s]["timed"], TL[s], i, acc[s], start=START[s[0]])
            CUR["choose"] = chooser_mix(s) if mix else chooser_rs(s) if spec[s[1]]["mode"] == "rs" else chooser(s); CUR["pend"] = PEND[s]; CUR["timed"] = mix
            cache = caches[s]; own = cache[at]; extra = cache[at + 1] if two else None
            out = layer(streams[s], mx.array([ids[s[0]]]), own, extra)
            mx.eval(out); streams[s] = out
            if i in FEAT and spec[s[1]]["mode"] == "exact": FEATS[f"{s[0]}|f{i}"] = np.array(body.hyper_connection_mixer(out)[0].astype(mx.float32)).astype(np.float16)
            cache[at] = None
            if two: cache[at + 1] = None
        at += 2 if two else 1
        lazy = {}
        for p in files: lazy.update(mx.load(p))
        layer.mlp.switch_mlp.update(tree_unflatten([(name, lazy[k]) for name, (p, k) in where[i].items()]))
        del lazy; mx.clear_cache(); evict(files)
        if i % 13 == 0 or i == NL - 1: guard(f"layer {i} ({time.time()-t00:.0f}s)")
    for s in seqs:
        due = PEND[s].pop(NL, None)
        if due is not None: streams[s] = deliver(streams[s], due); mx.eval(streams[s])
        if spec[s[1]]["mode"] == "mix":
            left = PEND[s].pop("timed", []); tend = TL[s].copy()
            if left:
                streams[s], _ = deliver_timed(streams[s], left, TL[s], NL, acc[s], start=START[s[0]]); mx.eval(streams[s])        # those done by the end of the last layer
                left = [c for c in left if (c[1] > TL[s][c[0]] + 1e-9).any()]
            for rows, done, lay, yl, wr in left:                                                                 # the token waits for the rest
                m = done > TL[s][rows] + 1e-9
                if m.any():
                    sel = mx.array(np.nonzero(m)[0].astype(np.int32))
                    streams[s], _ = deliver_timed(streams[s], [(rows[m], done[m], lay[m], yl[sel], wr[sel])], TL[s], NL, acc[s], final=True, start=START[s[0]]); mx.eval(streams[s])
                    np.maximum.at(tend, rows[m], done[m])
            if not spec[s[1]].get("apply", True): np.maximum(tend, CH[s], out=tend)      # reads still running at the end are waited for all the same
            acc[s]["time"] += float(tend[START[s[0]]:].sum())
        assert not PEND[s], (s, list(PEND[s]))
    return streams


def head_(st):
    return model.language_model.lm_head(body.hyper_connection_mixer(st)).astype(mx.float32)[0]


out = {}
REF = None
for gi, group in enumerate(SPECS):
    spec.update(group)
    names = list(group)
    if REF is None:
        assert "exact" in names, "the first SPEC must hold the arm 'exact'"
    S = sweep(names)
    if REF is None:
        REF = {n: S[(n, "exact")] for n in ids}          # the exact streams (small); their log-probabilities are remade per text
    print("name | reads | energy skipped | late: energy, mean layers late, share at the end | lost energy | log-loss + (SE over texts) | KL (SE) | same top | ms a token | tokens/s", flush=True)
    SC = {c: dict(sums=[], lens=[], kls=[], ags=[]) for c in names if spec[c]["mode"] != "exact"}
    for n in ids:
        lg = head_(REF[n]); blp = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
        bn = -mx.take_along_axis(blp[:-1], mx.array(ids[n][1:])[:, None], axis=-1)[:, 0]; bam = mx.argmax(lg, axis=-1)
        mx.eval(blp, bn, bam)
        if SAVEPOS: PERPOS[f"{n}|H"] = np.array(-(mx.exp(blp) * blp).sum(axis=-1)); PERPOS[f"{n}|pmax"] = np.array(mx.exp(blp).max(axis=-1))
        for c in SC:
            lg = head_(S[(n, c)]); lp = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
            nl = -mx.take_along_axis(lp[:-1], mx.array(ids[n][1:])[:, None], axis=-1)[:, 0]; dd = np.array(nl - bn)[START[n]:]
            kl = np.array((mx.exp(blp) * (blp - lp)).sum(axis=-1)); ag = np.array(mx.argmax(lg, axis=-1) == bam); k0 = max(START[n], 16)
            if SAVEPOS: PERPOS[f"{n}|{c}|kl"] = kl.astype(np.float32); PERPOS[f"{n}|{c}|d"] = dd.astype(np.float32)
            SC[c]["sums"].append(dd.sum()); SC[c]["lens"].append(len(dd)); SC[c]["kls"].append(kl[k0:].mean()); SC[c]["ags"].append(ag[k0:].mean())
        del blp, bn, bam; mx.clear_cache()
    for c in SC:
        sums = np.array(SC[c]["sums"]); lens = np.array(SC[c]["lens"], float); kls = np.array(SC[c]["kls"]); ags = SC[c]["ags"]; m = sums.sum() / lens.sum()
        se = np.sqrt(len(lens) / (len(lens) - 1) * ((sums - m * lens) ** 2).sum()) / lens.sum()
        klm = float((kls * lens).sum() / lens.sum()); kse = float(np.sqrt(len(lens) / (len(lens) - 1) * (((kls - klm) * lens) ** 2).sum()) / lens.sum())
        A = {k: sum(acc[(n, c)][k] for n in ids) for k in ("reads", "energy", "late_e", "late_n", "late_layers", "at_end", "lost", "lost_e", "cells_read", "time", "blocked", "cells_blocked")}
        cfg = spec[c]; phi = float(cfg.get("phi", 0.34)); lam = float(cfg.get("lam", 0.0))
        if cfg["mode"] in ("queue", "mix"): ms = A["time"] / Ttot
        elif cfg["mode"] in ("block", "rs"): ms = NL * TAU + (A["reads"] * phi + A["cells_read"] * lam) / Ttot
        elif "mu_block" in cfg: ms = NL * TAU + (A["blocked"] * phi + A["cells_blocked"] * lam) / Ttot      # if the late reads fit in the channel's idle time
        else: ms = float("nan")
        out[c] = dict(reads=A["reads"] / Ttot, energy=A["energy"] / Ttot / NL, late_energy=A["late_e"] / Ttot / NL,
                      late_layers=A["late_layers"] / max(A["late_n"], 1), at_end=A["at_end"] / max(A["late_n"], 1), late_n=A["late_n"] / Ttot,
                      lost_energy=A["lost_e"] / Ttot / NL, lost_n=A["lost"] / Ttot, blocked=A["blocked"] / Ttot, dnll=float(m), se=float(se), kl=klm, kl_se=kse,
                      agree=float((np.array(ags) * lens).sum() / lens.sum()), ms=ms, per_text_kl=kls.tolist(), spec=cfg)
        o = out[c]
        print(f"   {c:16s} | {o['reads']:6.1f} | {o['energy']:.3f} | {o['late_energy']:.3f}, {o['late_layers']:5.1f}, {100*o['at_end']:3.0f}% | {o['lost_energy']:.3f} | "
              f"{m:+.4f} ({se:.4f}) | {klm:.4f} ({kse:.4f}) | {100*o['agree']:.1f}% | {ms:6.1f} | {1000/ms if ms == ms else float('nan'):5.1f}", flush=True)
    json.dump(out, open(OUTJSON, "w"), indent=1)
    if SAVEPOS: np.savez_compressed(OUT + "/" + SAVEPOS, **PERPOS, **FEATS)
    S = {k: v for k, v in S.items() if k[1] == "exact"}; mx.clear_cache()
guard("end")
