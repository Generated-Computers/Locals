"""(ra_late.py) THE MIXED RULE IN GENERATION FROM THE SSD. Qwen4-35B-A3B token by token, experts read from the model's
files into slots (ra_gen.py's machinery). Rows of the batch are arms:

  mode "wait": the waiting rule (ra_policy.LayerMemory: an absent expert is read if mu * p > 1 and the token waits for
               it, otherwise it is skipped; mu "inf" is the exact model).
  mode "mix" : an absent expert with mu_block * p > 1 is read and waited for. Any other absent expert is read WITHOUT
               WAITING if the read channel can start it within `admit` ms of the layer's experts starting, else it is
               skipped. The unwaited read runs in a background thread while the GPU goes on; when it is done the
               expert is applied, from its slot, to the input its layer had saved, and the output is added to the
               streams at the start of the first layer that begins after the read was done (or after the last layer).

Every read is a real read of the SSD by native threads (rdlib.c): a cell's waited experts together, an unwaited expert alone; its duration
is measured. Each row has its own TIMELINE of a token: a layer step of TAU ms (the engine's; this harness computes far
slower), the router firing halfway, one read channel, waited reads first, a running read not interrupted.
TIMING=measured (default): a waited group takes the time its read really took, plus OVL ms if an unwaited read of the
row is running then (overlap.c measured that); unwaited reads follow one another, each taking its own measured time.
TIMING=table: the same with times from a table instead (a waited group of b experts WA + WB * b ms, an unwaited expert
UC ms): what overlap.c measured for experts stored as one record each. TIMING=const: late.py's model, one serial
channel, PHI ms a read plus LAM when it starts on an idle channel.

MODE=gen : generation from prompts. "follow" names the row whose chosen token a row takes next (default: its own, so
           the row runs free); "ref" the row its outputs are compared with (an exact row that follows it).
MODE=text: a saved set of generated answers (ra_genset.npz) replayed with its tokens; KL against its saved exact outputs.
"""
import fcntl, ctypes
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from ra_common import *
from ra_policy import LayerMemory, INF

ARMS = json.load(open(os.environ["ARMS"]))
B = len(ARMS); CAP = int(os.environ.get("CAP", "26")); S = CAP
MODE = os.environ.get("MODE", "gen"); TAG = os.environ.get("TAG", "ral")
TIMING = os.environ.get("TIMING", "measured"); PHI = float(os.environ.get("PHI", "0.34")); LAM = float(os.environ.get("LAM", "0.15"))
TAU = 0.325; ISSUE = 0.5
WA = float(os.environ.get("WA", "0.35")); WB = float(os.environ.get("WB", "0.35")); UC = float(os.environ.get("UC", "0.69"))   # TIMING=table
OVL = float(os.environ.get("OVL", "0.33"))       # ms a waited read loses when an unwaited read is running (overlap.c, measured)
ONLY = os.environ.get("ONLY"); LIMIT = int(os.environ.get("LIMIT", "0"))
for a in ARMS:
    a.setdefault("mode", "wait"); a["mu"] = INF if a.get("mu") in ("inf", None) else float(a["mu"])
    if a["mode"] == "mix": a["mu_block"] = float(a["mu_block"]); a.setdefault("admit", 0.2)
assert B <= 8

model, tok = load_dense()
from locals.models import qwen4_moe
body = model.language_model.model; layers = body.layers; NL = len(layers); NHC = body.args.hc_count
lm_head = model.language_model.lm_head; mixer = body.hyper_connection_mixer
IDX = {id(l): i for i, l in enumerate(layers)}

layout = {}
for f, k, dt, sh, off, nb in json.load(open(OUT + "/layout.json")):
    m = re.match(r"model\.language_model\.layers\.(\d+)\.mlp\.switch_mlp\.(\w+)\.(\w+)$", k)
    if m: layout[(int(m.group(1)), m.group(2), m.group(3))] = (f, dt, sh, off, nb)
FDS = {}


def fd_of(f):
    if f not in FDS:
        fd = os.open(BUILD + "/" + f, os.O_RDONLY)
        fcntl.fcntl(fd, 48, 1)       # F_NOCACHE: every read is a read of the SSD
        fcntl.fcntl(fd, 45, 0)       # F_RDAHEAD off
        FDS[f] = fd
    return FDS[f]


POOL, TENS, RAW = [], [], []
for i in range(NL):
    sw = layers[i].mlp.switch_mlp; d = {}; lst = []
    for proj in ("gate_proj", "up_proj", "down_proj"):
        mod = getattr(sw, proj)
        q = dict(gs=mod.group_size, bits=mod.bits, mode=mod.mode)
        for kind in ("weight", "scales", "biases"):
            f, dt, sh, off, nb = layout[(i, proj, kind)]
            per = nb // E
            raw = mx.zeros((B * S, sh[1], sh[2]), dtype=mx.uint32 if dt == "U32" else mx.uint16); mx.eval(raw)
            arr = raw if dt == "U32" else raw.view(mx.bfloat16); mx.eval(arr)
            mv = memoryview(raw).cast("B"); assert mv.nbytes == B * S * per and not mv.readonly
            q[kind] = arr; lst.append(dict(fd=fd_of(f), off=off, per=per, mv=mv, addr=ctypes.addressof(ctypes.c_char.from_buffer(mv)))); RAW.append(raw)
        d[proj] = q
    POOL.append(d); TENS.append(lst)
EXPERT_BYTES = [sum(q["per"] for q in TENS[i]) for i in range(NL)]
print(f"slots: {B} rows x {S} experts x {NL} layers = {sum(r.nbytes for r in RAW)/1e9:.2f} GB", flush=True)
guard("slots made")
RD = ctypes.CDLL(OUT + "/rdlib.dylib"); RD.read_ranges.restype = ctypes.c_double      # native reads: the time is the SSD's, not Python's
RD.read_ranges.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
assert RD.rd_init() == 0
CHAN = ThreadPoolExecutor(1)          # the read channel: one read (an unwaited expert, or a cell's waited experts together) at a time
IO = dict(experts=0, bytes=0, sec=0.0, unwaited=0, unwaited_sec=0.0, step_sec=0.0, steps=0)


def read_job(i, pairs, waited):
    """Experts of layer i into their slots, pairs = [(expert, row * S + slot)], all their ranges in parallel; returns the
    milliseconds the read of the SSD took. Nothing is shared between rows: each row reads what it asks for."""
    tasks = [(q, e, s0) for e, s0 in pairs for q in TENS[i]]; n = len(tasks)
    ms = RD.read_ranges(0, n, (ctypes.c_int * n)(*[q["fd"] for q, e, s0 in tasks]), (ctypes.c_uint64 * n)(*[q["addr"] + s0 * q["per"] for q, e, s0 in tasks]),
                        (ctypes.c_uint64 * n)(*[q["per"] for q, e, s0 in tasks]), (ctypes.c_int64 * n)(*[q["off"] + e * q["per"] for q, e, s0 in tasks]))
    assert ms >= 0, "read failed"
    dt = ms / 1e3
    IO["experts"] += len(pairs); IO["bytes"] += len(pairs) * EXPERT_BYTES[i]; IO["sec"] += dt
    if waited: IO["groups"] = IO.get("groups", 0) + 1
    else: IO["unwaited"] += 1; IO["unwaited_sec"] += dt
    return dt * 1e3


def experts(i, x, sl):
    """The outputs of the experts in slots sl (n, 1, k) on x (n, 1, hidden): (n, 1, k, hidden). As mlx-lm's SwitchGLU."""
    P = POOL[i]; act = layers[i].mlp.switch_mlp.activation

    def lin(name, v):
        q = P[name]
        return mx.gather_qmm(v, q["weight"], q["scales"], q["biases"], rhs_indices=sl, transpose=True, group_size=q["gs"], bits=q["bits"], mode=q["mode"])
    xe = mx.expand_dims(x, (-2, -3))
    return lin("down_proj", act(lin("up_proj", xe), lin("gate_proj", xe))).squeeze(-2)


class MixMem:
    """LRU memory of one layer for one row, with slots (as LayerMemory's)."""

    def __init__(self, cap):
        self.cap = cap; self.mem = OrderedDict(); self.free = list(range(cap - 1, -1, -1))

    def place(self, fetch, tr):
        need = len(self.mem) + len(fetch) - self.cap
        if need > 0:
            cur = set(tr)
            for e in [e for e in self.mem if e not in cur][:need]: self.free.append(self.mem.pop(e))
        out = []
        for e in fetch:
            s = self.free.pop(); self.mem[e] = s; out.append(s)
        return out


CUR = {}
TL = np.zeros(B); CH = np.zeros(B)                 # per row, this token: when the layer starts; when the channel is free (ms)
PENDING = [[] for _ in range(B)]                   # unwaited reads whose output is not yet in the streams
ST = [dict(waited=0, unwaited=0, cells_waited=0, energy=0.0, late_e=0.0, late_layers=0.0, at_end=0, time=0.0, tokens=0, durw=0.0, duru=0.0, forced=0) for _ in ARMS]


def finalize(r):
    """The reads of row r that were issued without waiting are now given their place on the row's channel."""
    for it in PENDING[r]:
        if it["done"] is not None: continue
        dur = it["fut"].result()
        if TIMING == "const": dur = PHI + (LAM if CH[r] < it["moe"] - 1e-9 else 0.0)
        else:
            if TIMING == "table": dur = UC
            CUR["est"] = 0.98 * CUR["est"] + 0.02 * dur
            if CUR["count"]: ST[r]["duru"] += dur
        it["done"] = max(CH[r], it["moe"]) + dur; CH[r] = it["done"]


def deliver(streams, layer, final=False):
    """Late outputs whose reads were done when this layer starts (all of them after the last layer) go into the streams."""
    adds = None
    for r in range(B):
        due = [it for it in PENDING[r] if final or (it["done"] is not None and it["done"] <= TL[r] + 1e-9)]
        if not due: continue
        PENDING[r] = [it for it in PENDING[r] if not any(it is d for d in due)]
        tot = None
        for it in due:
            y = experts(it["i"], it["x"], mx.array(np.array([[[it["slot"]]]], np.int32)))[:, :, 0] * it["w"]          # (1, 1, hidden)
            dlt = (y.astype(mx.float32)[..., None, :] * it["wts"][..., None]).reshape(1, 1, -1)
            tot = dlt if tot is None else tot + dlt
            if CUR["count"]:
                late = it["done"] > TL[r] + 1e-9
                ST[r]["late_layers"] += layer - it["i"] - 1; ST[r]["at_end"] += int(final and late)
        if adds is None: adds = [None] * B
        adds[r] = tot
    if adds is None: return streams
    z = mx.zeros((1, 1, streams.shape[-1]), dtype=mx.float32)
    return (streams.astype(mx.float32) + mx.concatenate([a if a is not None else z for a in adds], axis=0)).astype(streams.dtype)


def feed(self, streams):
    i = IDX[id(self)]; mlp = self.mlp
    x, weights = self.mlp_hyper_connection(streams)
    gates = mx.softmax(mlp.gate(x).astype(mx.float32), axis=-1, precise=True)            # (B, 1, 256)
    mx.eval(gates, x, weights)                                                            # the GPU works here; unwaited reads of the layer before run meanwhile
    g = np.array(gates[:, 0]).astype(np.float64)
    order = np.argsort(-g, axis=1)[:, :K]
    sl = np.zeros((B, K), np.int32); wt = np.zeros((B, K), np.float32)
    plan = []
    cnt = CUR["count"]
    for r, a in enumerate(ARMS):
        finalize(r)
        tr = order[r].tolist(); w = g[r, tr]; w = w / w.sum(); p = w * w; p = p / p.sum()
        mem = CUR["mems"][r][i]; st = ST[r]
        rt = TL[r] + ISSUE * TAU
        if a["mode"] == "wait":
            keep, slots, fetched = mem.step(tr, p.tolist(), None, None, w.tolist())
            some = next(s for s in slots if s >= 0)
            sl[r] = [r * S + (s if s >= 0 else some) for s in slots]; wt[r] = [w[j] if keep[j] else 0.0 for j in range(K)]
            st["energy"] += sum(p[j] for j in range(K) if not keep[j]) * cnt
            plan.append((r, rt, [(e, r * S + s) for e, s in fetched], []))
            continue
        blk = []; late = []; skipped = []; pres = []
        for j in np.argsort(-p).tolist():
            e = tr[j]
            if e in mem.mem: pres.append(j); mem.mem.move_to_end(e)
            elif a["mu_block"] * p[j] > 1.0: blk.append(j)
            elif a["mu"] * p[j] > 1.0: late.append(j)
            else: skipped.append(j)
        if not pres and not blk:
            j = int(np.argmax(p)); (late if j in late else skipped).remove(j); blk.append(j); st["forced"] += cnt
        # the unwaited: only what the channel can start within `admit` of the experts starting (the waited go first)
        adm = []
        busy = max(CH[r] - rt, 0.0) if (not blk or TIMING != "const") else 0.0
        est = CUR["est"]
        for j in late:
            if busy > a["admit"]: skipped.append(j); continue
            adm.append(j); busy += est
        fslots = mem.place([tr[j] for j in blk + adm], tr)
        slot_of = {j: s for j, s in zip(blk + adm, fslots)}
        for j in pres: slot_of[j] = mem.mem[tr[j]]
        now = pres + blk
        some = slot_of[now[0]]
        for j in range(K):
            sl[r, j] = r * S + (slot_of[j] if j in now else some); wt[r, j] = w[j] if j in now else 0.0
        st["energy"] += sum(p[j] for j in skipped) * cnt; st["late_e"] += sum(p[j] for j in adm) * cnt
        plan.append((r, rt, [(tr[j], r * S + slot_of[j]) for j in blk], [(tr[j], r * S + slot_of[j], float(w[j])) for j in adm]))
    wf = {r: CHAN.submit(read_job, i, wl, True) for r, rt, wl, ul in plan if wl}          # the waited first: a cell's experts together
    uf = {(r, slot): CHAN.submit(read_job, i, [(e, slot)], False) for r, rt, wl, ul in plan for e, slot, wj in ul}
    for r, rt, wl, ul in plan:
        st = ST[r]; moe = rt
        if wl:
            dur = wf[r].result()
            if TIMING == "const":                 # late.py's model: one serial channel
                cost = (LAM if CH[r] < rt - 1e-9 else 0.0) + PHI * len(wl); moe = max(CH[r], rt) + cost; CH[r] = moe
            else:                                 # measured: the group's own read time, plus what a running unwaited read costs it
                if TIMING == "table": dur = WA + WB * len(wl)
                cost = dur + (OVL if CH[r] > rt + 1e-9 else 0.0); st["durw"] += cost * cnt; st["ovl"] = st.get("ovl", 0) + int(CH[r] > rt + 1e-9) * cnt
                moe = rt + cost
            st["waited"] += len(wl) * cnt; st["cells_waited"] += cnt
        for e, slot, wj in ul:
            PENDING[r].append(dict(i=i, slot=slot, w=mx.array(wj).astype(x.dtype), x=x[r: r + 1], wts=weights[r: r + 1], fut=uf[(r, slot)], moe=moe, done=None))
            st["unwaited"] += cnt
        TL[r] = moe + (1.0 - ISSUE) * TAU
    y = (experts(i, x, mx.array(sl)[:, None]) * mx.array(wt)[:, None].astype(x.dtype)[..., None]).sum(axis=-2)
    y = y + mx.sigmoid(mlp.shared_expert_gate(x)) * mlp.shared_expert(x)
    return self.mlp_hyper_connection.put(streams, y, weights)


qwen4_moe.DecoderLayer.feed = feed
_layer_call = qwen4_moe.DecoderLayer.__call__


def layer_call(self, streams, tokens, cache=None, extra=None):
    return _layer_call(self, deliver(streams, IDX[id(self)]), tokens, cache, extra)


qwen4_moe.DecoderLayer.__call__ = layer_call


def make_mems():
    return [[LayerMemory(CAP, a["mu"]) if a["mode"] == "wait" else MixMem(CAP) for _ in range(NL)] for a in ARMS]


def step(tokens, cache):
    """One token for every row: the log-probabilities of the next token (B, vocabulary), not yet evaluated."""
    TL[:] = 0.0; CH[:] = 0.0
    st = body.streams(mx.array(np.asarray(tokens, np.int32))[:, None], cache)
    for r in range(B): finalize(r)
    tend = TL.copy()
    for r in range(B):
        for it in PENDING[r]: tend[r] = max(tend[r], it["done"])
    st = deliver(st, NL, final=True)
    if CUR["count"]:
        for r in range(B): ST[r]["time"] += tend[r]; ST[r]["tokens"] += 1
    lg = lm_head(mixer(st))[:, -1].astype(mx.float32)
    return lg - mx.logsumexp(lg, axis=-1, keepdims=True)


CUR["est"] = 0.9 if TIMING != "const" else PHI
res = {a["name"]: [] for a in ARMS}
T0 = time.time()
texts_out = {}

if MODE == "text":
    Z = np.load(os.environ.get("ZFILE", OUT + "/ra_genset.npz")); names = [k[:-4] for k in Z.files if k.endswith("/ids")]
    if ONLY: names = [n for n in names if n in ONLY.split(",")]
    for n in names:
        ids_n = Z[n + "/ids"].astype(np.int64)
        if LIMIT: ids_n = ids_n[:LIMIT]
        T = len(ids_n); P0 = max(int(Z[n + "/P"]) - 1, 0); K0 = max(P0, 16)
        lg = lm_head(mixer(mx.array(Z[n + "/st"][:T]).view(mx.bfloat16)[:, None]))[:, 0].astype(mx.float32)
        LE = lg - mx.logsumexp(lg, axis=-1, keepdims=True); PE = mx.exp(LE); mx.eval(LE, PE); del lg
        cache = model.make_cache(); CUR["mems"] = make_mems()
        kl = np.zeros((B, T)); ag = np.zeros((B, T), bool)
        for t in range(T):
            CUR["count"] = int(t >= P0); t1 = time.perf_counter()
            lp = step(np.full(B, ids_n[t]), cache)
            kl_t = (PE[t][None] * (LE[t][None] - lp)).sum(axis=-1); ag_t = mx.argmax(lp, axis=-1) == mx.argmax(LE[t])
            mx.eval(kl_t, ag_t); kl[:, t] = np.array(kl_t); ag[:, t] = np.array(ag_t)
            IO["step_sec"] += time.perf_counter() - t1; IO["steps"] += 1
            if IO["steps"] % 256 == 0: guard(f"{n} token {t} ({time.time()-T0:.0f}s)")
        for r, a in enumerate(ARMS): res[a["name"]].append(dict(name=n, T=T - P0, kl=float(kl[r, K0:].mean()), agree=float(ag[r, K0:].mean())))
        del LE, PE, cache; mx.clear_cache()
        print(f"{n}: {T} tokens, {time.time()-T0:.0f}s so far | " + " | ".join(f"{a['name']} kl {res[a['name']][-1]['kl']:.3f}" for a in ARMS), flush=True)
else:
    prompts = json.load(open(os.environ.get("PROMPTS", OUT + "/ra_prompts.json")))
    if ONLY: prompts = {k: v for k, v in prompts.items() if k in ONLY.split(",")}
    GEN = int(os.environ.get("GEN", "256"))
    by = {a["name"]: r for r, a in enumerate(ARMS)}
    follow = np.array([by[a.get("follow", a["name"])] for a in ARMS]); ref = np.array([by[a.get("ref", a["name"])] for a in ARMS])
    eos = set(tok.encode("<|im_end|>") + tok.encode("<|endoftext|>")) | ({tok.eos_token_id} if tok.eos_token_id is not None else set())
    for n, q in prompts.items():
        pid = np.array(tok.encode(chat(tok, q)), np.int64); P = len(pid)
        cache = model.make_cache(); CUR["mems"] = make_mems()
        hist = np.zeros((P + GEN, B), np.int64); hist[:P] = pid[:, None]
        kl = []; ag = []; made = 0
        for t in range(P + GEN):
            CUR["count"] = int(t >= P - 1); t1 = time.perf_counter()
            lp = step(hist[t], cache)
            if t < P - 1:
                mx.eval(lp); nxt = np.full(B, pid[t + 1])
            else:
                ch = mx.argmax(lp, axis=-1)
                lr = lp[mx.array(ref)]
                kl_t = (mx.exp(lr) * (lr - lp)).sum(axis=-1); ag_t = mx.argmax(lp, axis=-1) == mx.argmax(lr, axis=-1)
                ch = ch[mx.array(follow)]
                mx.eval(ch, kl_t, ag_t); nxt = np.array(ch).astype(np.int64)
                kl.append(np.array(kl_t)); ag.append(np.array(ag_t)); made += 1
            IO["step_sec"] += time.perf_counter() - t1; IO["steps"] += 1
            if t + 1 == P + GEN or (t >= P - 1 and any(int(nxt[r]) in eos for r in set(follow.tolist()))): break
            hist[t + 1] = nxt
            if IO["steps"] % 256 == 0: guard(f"{n} token {t} ({time.time()-T0:.0f}s)")
        kl = np.array(kl); ag = np.array(ag)
        for r, a in enumerate(ARMS):
            res[a["name"]].append(dict(name=n, T=made, kl=float(kl[:, r].mean()), agree=float(ag[:, r].mean())))
            texts_out[f"{n}|{a['name']}"] = tok.decode(hist[P: P + made, r].tolist())
        del cache; mx.clear_cache()
        print(f"{n}: prompt {P}, generated {made}, {time.time()-T0:.0f}s so far | " + " | ".join(f"{a['name']} kl {res[a['name']][-1]['kl']:.3f}" for a in ARMS), flush=True)
    json.dump(texts_out, open(f"{OUT}/{TAG}_texts.json", "w"), indent=1, ensure_ascii=False)

out = {}
print(f"timing: {TIMING}" + (f" (phi {PHI}, lam {LAM})" if TIMING == "const" else "") + f"; layer step {TAU} ms", flush=True)
print("arm | reads a token: waited + unwaited | energy skipped / late | mean layers late, share after the last layer | KL +- SE over texts | same top | ms an expert (waited, unwaited) | ms a token | tokens/s", flush=True)
for r, a in enumerate(ARMS):
    tx = res[a["name"]]; st = ST[r]; n = max(st["tokens"], 1)
    wt = np.array([x["T"] for x in tx], float); kls = np.array([x["kl"] for x in tx]); klm = float((kls * wt).sum() / wt.sum())
    kse = float(np.sqrt(len(wt) / max(len(wt) - 1, 1) * (((kls - klm) * wt) ** 2).sum()) / wt.sum()) if len(wt) > 1 else 0.0
    agm = float((np.array([x["agree"] for x in tx]) * wt).sum() / wt.sum())
    out[a["name"]] = dict(arm={k: (v if v != INF else "inf") for k, v in a.items()}, waited=st["waited"] / n, unwaited=st["unwaited"] / n, energy=st["energy"] / n / NL, late_energy=st["late_e"] / n / NL,
                          late_layers=st["late_layers"] / max(st["unwaited"], 1), at_end=st["at_end"] / max(st["unwaited"], 1), kl=klm, kl_se=kse, agree=agm,
                          ms_waited=st["durw"] / max(st["waited"], 1), ms_waited_cell=st["durw"] / max(st["cells_waited"], 1), cells_waited=st["cells_waited"] / n, ms_unwaited=st["duru"] / max(st["unwaited"], 1), ms=st["time"] / n, tokens=st["tokens"], forced=st["forced"] / n, texts=tx)
    o = out[a["name"]]
    print(f"   {a['name']:14s} | {o['waited']:5.1f} + {o['unwaited']:4.1f} | {o['energy']:.3f} / {o['late_energy']:.3f} | {o['late_layers']:.2f}, {100*o['at_end']:.0f}% | {klm:.4f} +- {kse:.4f} | {100*agm:.1f}% | "
          f"{o['ms_waited']:.2f}, {o['ms_unwaited']:.2f} | {o['ms']:.1f} | {1000/max(o['ms'],1e-9):.1f}", flush=True)
out["_io"] = dict(IO, wall=time.time() - T0, timing=TIMING)
print(f"read from the SSD: {IO['experts']} experts, {IO['bytes']/1e9:.1f} GB in {IO['sec']:.0f}s; {IO.get('groups', 0)} waited groups; "
      f"{IO['unwaited']} unwaited experts, {IO['unwaited_sec']/max(IO['unwaited'],1)*1e3:.2f} ms each, read while the GPU computed; steps {IO['steps']} in {IO['step_sec']:.0f}s", flush=True)
json.dump(out, open(f"{OUT}/{TAG}.json", "w"), indent=1)
guard("end")
