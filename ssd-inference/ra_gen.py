"""(ra_gen.py) Qwen4-35B-A3B run TOKEN BY TOKEN with its experts on the SSD: the dense weights (2.3 GB) are in memory,
each layer keeps room for CAP experts per row, and an expert that a rule decides to read is read from the model's
files (9 byte ranges) straight into its slot. Nothing else of the experts is ever in memory.

Rows of the batch are ARMS: the same tokens under different rules (ra_policy.LayerMemory). A rule may look at a
prediction of the next tokens' requests:
  pred "oracle": the exact model's routing of the true next w tokens (MODE=text only);
  pred "draft" : RUN-AHEAD. After a token, the row's state is forked and the model is run DRAFT_W tokens ahead on its
                 own greedy guesses with every absent expert skipped (no reads); the routers' choices in that run are
                 the prediction. "lag": the newest draft the rule may use was launched lag tokens ago.
  pred "chase" : the run-ahead under REAL TIMING (see chase_begin): one run-ahead per row that makes "rho" tokens while
                 the row makes one and is restarted when its guess of a token is wrong. Needs DRAFT_M=1.
  DRAFT_KIND=win: instead of token after token, one pass over a window of guessed tokens.
MODE=text: the 21 texts of plan_eval.py, each token given (the draft never sees the true continuation); log-loss and
           KL against the exact model's outputs saved by ra_exact.py.
MODE=gen : free generation from prompts; "follow" names the row whose chosen token a row takes as its next input,
           "ref" the row (an exact arm) its outputs are compared with.
           SAVE_SET=file saves the exact row's tokens, outputs and routing; MODE=text with ZFILE=TMFILE=file then
           replays that generated text under any arms (reads and losses counted from the end of the prompt).
"""
import copy, fcntl
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from ra_common import *
from ra_policy import LayerMemory, INF

ARMS = json.load(open(os.environ["ARMS"]))
B = len(ARMS); CAP = int(os.environ.get("CAP", "26")); S = CAP
MODE = os.environ.get("MODE", "text"); TAG = os.environ.get("TAG", "ra")
DRAFT_M = int(os.environ.get("DRAFT_M", "1"))
ONLY = os.environ.get("ONLY"); LIMIT = int(os.environ.get("LIMIT", "0"))
for a in ARMS:
    a["mu"] = INF if a.get("mu") in ("inf", None) else float(a["mu"])
    a.setdefault("nu", 0.03); a.setdefault("w", 0); a.setdefault("pred", "none"); a.setdefault("lag", 0); a.setdefault("trust", 1.0); a.setdefault("wthr", None)
USE_DRAFT = any(a["pred"] in ("draft", "chase") for a in ARMS) or bool(os.environ.get("FORCE_DRAFT"))
USE_CHASE = any(a["pred"] == "chase" for a in ARMS)
DRAFT_W = int(os.environ.get("DRAFT_W", "0")) or max([a["w"] + a["lag"] for a in ARMS if a["pred"] in ("draft", "chase")], default=8) + DRAFT_M
assert not USE_CHASE or DRAFT_M == 1
assert B <= 8

model, tok = load_dense()
from locals.models import qwen4_moe
body = model.language_model.model; layers = body.layers; NL = len(layers)
lm_head = model.language_model.lm_head; mixer = body.hyper_connection_mixer
IDX = {id(l): i for i, l in enumerate(layers)}

# ---- the slots: per layer, B * S experts' worth of each of the 9 tensors, filled in place from the files
layout = {}
for f, k, dt, sh, off, nb in json.load(open(OUT + "/layout.json")):
    m = re.match(r"model\.language_model\.layers\.(\d+)\.mlp\.switch_mlp\.(\w+)\.(\w+)$", k)
    if m: layout[(int(m.group(1)), m.group(2), m.group(3))] = (f, dt, sh, off, nb)
FDS = {}


def fd_of(f):
    if f not in FDS:
        fd = os.open(BUILD + "/" + f, os.O_RDONLY)
        if not os.environ.get("CACHED"):
            fcntl.fcntl(fd, 48, 1)       # F_NOCACHE: every read is a read of the SSD
            fcntl.fcntl(fd, 45, 0)       # F_RDAHEAD off
        FDS[f] = fd
    return FDS[f]


POOL, TENS, RAW = [], [], []
for i in range(NL):
    sw = layers[i].mlp.switch_mlp; d = {}; lst = []
    for proj in ("gate_proj", "up_proj", "down_proj"):
        mod = getattr(sw, proj)
        assert getattr(mod, "global_scale", None) is None and "bias" not in mod
        q = dict(gs=mod.group_size, bits=mod.bits, mode=mod.mode)
        for kind in ("weight", "scales", "biases"):
            f, dt, sh, off, nb = layout[(i, proj, kind)]
            per = nb // E
            raw = mx.zeros((B * S, sh[1], sh[2]), dtype=mx.uint32 if dt == "U32" else mx.uint16); mx.eval(raw)
            arr = raw if dt == "U32" else raw.view(mx.bfloat16); mx.eval(arr)
            mv = memoryview(raw).cast("B"); assert mv.nbytes == B * S * per and not mv.readonly
            q[kind] = arr; lst.append(dict(fd=fd_of(f), off=off, per=per, mv=mv)); RAW.append(raw)
        d[proj] = q
    POOL.append(d); TENS.append(lst)
EXPERT_BYTES = [sum(q["per"] for q in TENS[i]) for i in range(NL)]
print(f"slots: {B} rows x {S} experts x {NL} layers = {sum(r.nbytes for r in RAW)/1e9:.2f} GB; an expert is {min(EXPERT_BYTES)/1e6:.2f} to {max(EXPERT_BYTES)/1e6:.2f} MB; "
      f"bits per layer (gate/up/down): {sorted({(POOL[i]['gate_proj']['bits'], POOL[i]['up_proj']['bits'], POOL[i]['down_proj']['bits']) for i in range(NL)})}", flush=True)
guard("slots made")
EX = ThreadPoolExecutor(8)
IO = dict(experts=0, bytes=0, sec=0.0, draft_sec=0.0, draft_tokens=0, step_sec=0.0, steps=0)


def read_experts(i, fetches):
    """fetches: expert -> the slots (row * S + slot) it goes to. One read of the SSD per expert and tensor; further rows copy."""
    t0 = time.perf_counter()

    def rd(task):
        q, e, slots = task; per = q["per"]; mv = q["mv"]; s0 = slots[0]
        got = os.preadv(q["fd"], [mv[s0 * per: (s0 + 1) * per]], q["off"] + e * per)
        assert got == per, (got, per)
        for s in slots[1:]: mv[s * per: (s + 1) * per] = mv[s0 * per: (s0 + 1) * per]
    list(EX.map(rd, [(q, e, slots) for e, slots in fetches.items() for q in TENS[i]]))
    IO["experts"] += len(fetches); IO["bytes"] += len(fetches) * EXPERT_BYTES[i]; IO["sec"] += time.perf_counter() - t0


def experts(i, x, sl):
    """The outputs of the experts in slots sl (B, 1, 8) on x (B, 1, hidden): (B, 1, 8, hidden). As mlx-lm's SwitchGLU."""
    P = POOL[i]; act = layers[i].mlp.switch_mlp.activation

    def lin(name, v):
        q = P[name]
        return mx.gather_qmm(v, q["weight"], q["scales"], q["biases"], rhs_indices=sl, transpose=True, group_size=q["gs"], bits=q["bits"], mode=q["mode"])
    xe = mx.expand_dims(x, (-2, -3))
    return lin("down_proj", act(lin("up_proj", xe), lin("gate_proj", xe))).squeeze(-2)


if os.environ.get("CHECK"):
    # the bytes read into a slot are the model's, and the slot computes what the model's own layer computes
    where = expert_files(); i = 7; sw = layers[i].mlp.switch_mlp
    read_experts(i, {e: [s] for s, e in enumerate((3, 77, 200, 255, 0, 131, 42, 9))})
    lazy = {}
    for p in {p for p, k in where[i].values()}: lazy.update(mx.load(p))
    sw.update(tree_unflatten([(name, lazy[k]) for name, (p, k) in where[i].items()]))
    x = mx.random.normal((1, 1, body.args.hidden_size)).astype(mx.bfloat16)
    ref = sw(x, mx.array([[[3, 77, 200, 255, 0, 131, 42, 9]]])); mine = experts(i, mx.repeat(x, B, 0), mx.broadcast_to(mx.arange(8)[None, None], (B, 1, 8)))
    mx.eval(ref, mine)
    print("CHECK: slots against the model's layer, max abs difference", mx.abs(ref[0].astype(mx.float32) - mine[0].astype(mx.float32)).max().item(), "of max", mx.abs(ref).max().item(), flush=True)
    lazy = {}
    for p in {p for p, k in where[i].values()}: lazy.update(mx.load(p))
    sw.update(tree_unflatten([(name, lazy[k]) for name, (p, k) in where[i].items()])); del lazy, ref; mx.clear_cache(); evict({p for p, k in where[i].values()})
    IO.update(experts=0, bytes=0, sec=0.0)

CUR = dict(mode="real")
DRAFTS = deque(maxlen=64)
ORA = {}


def predict(r, i, t):
    a = ARMS[r]
    if a["pred"] == "oracle":
        return ORA["top"][t + 1: t + 1 + a["w"], i], ORA["p"][t + 1: t + 1 + a["w"], i]
    if a["pred"] == "chase":
        c = CUR["chase"][r]
        return (None, None) if c is None else (c[0][:, i], c[1][:, i])
    if a["pred"] == "draft":
        need = t - 1 - a["lag"]
        for base, top, p, toks in reversed(DRAFTS):
            if base <= need:
                j = t - base
                return top[j: j + a["w"], r, i], p[j: j + a["w"], r, i]
    return None, None


BYBASE = {}
CH = [dict(b0=None, pb0=None, pF=-1, restarts=0, lead=0, n=0, cons=0) for _ in ARMS]


def chase_begin(t):
    """pred "chase": ONE run-ahead per row under real timing. It is forked from the row's state after a token, runs on its
    own guesses, and makes rho tokens while the row makes one (rho = the SSD wait of a real token over the compute of a
    run-ahead token). When its guess of a token turns out wrong it is restarted from the row's state. Before real step t
    it has made floor(rho * (t - b0 - 1)) tokens since its restart after token b0; of those, the positions after t (at
    most w) are the prediction. Emulated from the drafts launched at every token: a run-ahead restarted at b0 and right
    so far IS the draft launched at b0 (positions past that draft's end are taken from the oldest later draft reaching them).
    "stale": positions the new run-ahead has not reached keep the prediction of the one before it."""
    CUR["chase"] = [None] * B
    if t == 0: return
    hist = CUR["hist"]
    for r, a in enumerate(ARMS):
        if a["pred"] != "chase": continue
        c = CH[r]; rho = a["rho"]; w = a["w"]

        def entry(b0, q):
            b = max(b0, q - DRAFT_W); d = BYBASE.get(b)
            return (d, q - b - 1) if d is not None and 0 <= q - b - 1 < d[0].shape[0] else (None, 0)
        ok = False
        if c["b0"] is not None:
            d, j = entry(c["b0"], t); ok = d is not None and d[2][j, r] == hist[t, r]
        if not ok:
            if c["b0"] is not None: c["pb0"] = c["b0"]; c["pF"] = c["b0"] + int(rho * (t - 1 - c["b0"]) + 1e-9)
            c["b0"] = t - 1; c["restarts"] += CUR["count"]
        else: c["cons"] += CUR["count"]
        b0 = c["b0"]; F = min(b0 + int(rho * (t - b0 - 1) + 1e-9), t + w)
        tops, ps = [], []
        for q in range(t + 1, t + w + 1):
            if q <= F: d, j = entry(b0, q)
            elif a.get("stale") and c["pb0"] is not None and q <= c["pF"]: d, j = entry(c["pb0"], q)
            else: d = None
            if d is None: break
            tops.append(d[0][j, r]); ps.append(d[1][j, r])
        c["lead"] += len(tops) * CUR["count"]; c["n"] += CUR["count"]
        if tops: CUR["chase"][r] = (np.stack(tops), np.stack(ps))
    for b in [b for b in BYBASE if b < t - 80]: del BYBASE[b]


def feed(self, streams):
    i = IDX[id(self)]; mlp = self.mlp
    x, weights = self.mlp_hyper_connection(streams)
    gates = mx.softmax(mlp.gate(x).astype(mx.float32), axis=-1, precise=True)            # (B, 1, 256)
    if CUR["mode"] == "draft":                                                            # absent experts skipped, nothing read, no pause
        inds = mx.argpartition(gates, kth=-K, axis=-1)[..., -K:]
        sc = mx.take_along_axis(gates, inds, axis=-1); w = sc / sc.sum(axis=-1, keepdims=True)
        slot = mx.take_along_axis(mx.broadcast_to(CUR["slotmap"][i][:, None, :], gates.shape), inds, axis=-1)
        pres = slot >= 0
        y = (experts(i, x, mx.where(pres, slot, CUR["rowbase"])) * (w * pres).astype(x.dtype)[..., None]).sum(axis=-2)
        CUR["drec"][i] = (inds, w)
    else:
        g = np.array(gates[:, 0]).astype(np.float64)
        t = CUR["t"]; mems = CUR["mems"]
        order = np.argsort(-g, axis=1)[:, :K]
        sl = np.zeros((B, K), np.int32); wt = np.zeros((B, K), np.float32); fetches = {}
        for r in range(B):
            tr = order[r]; w = g[r, tr]; w = w / w.sum(); p = w * w; p = p / p.sum()
            ptop, pp = predict(r, i, t)
            keep, slots, fetched = mems[r][i].step(tr.tolist(), p.tolist(), ptop, pp, w.tolist())
            for e, s in fetched: fetches.setdefault(e, []).append(r * S + s)
            some = next(s for s in slots if s >= 0)
            sl[r] = [r * S + (s if s >= 0 else some) for s in slots]
            wt[r] = [w[j] if keep[j] else 0.0 for j in range(K)]
            CUR["actp"][r, i] = p
        CUR["act"][:, i] = order
        if fetches: read_experts(i, fetches)
        y = (experts(i, x, mx.array(sl)[:, None]) * mx.array(wt)[:, None].astype(x.dtype)[..., None]).sum(axis=-2)
    y = y + mx.sigmoid(mlp.shared_expert_gate(x)) * mlp.shared_expert(x)
    return self.mlp_hyper_connection.put(streams, y, weights)


qwen4_moe.DecoderLayer.feed = feed
ROWBASE = mx.array((np.arange(B) * S).astype(np.int32))[:, None, None]
DRAFT_KIND = os.environ.get("DRAFT_KIND", "seq"); WIN = {}


def run_draft(cache, nxt, base):
    """Fork the rows' state after token `base` and run DRAFT_W tokens ahead: the first is the true next token of each
    row (nxt), the rest are the fork's own greedy guesses. Experts not in a row's memory are skipped."""
    t0 = time.perf_counter()
    fork = copy.deepcopy(cache)
    sm = np.full((NL, B, E), -1, np.int32)
    for r in range(B):
        for i in range(NL):
            m = CUR["mems"][r][i].mem
            if m: sm[i, r, list(m.keys())] = r * S + np.fromiter(m.values(), np.int64, len(m))
    CUR["slotmap"] = [mx.array(sm[i]) for i in range(NL)]; CUR["rowbase"] = ROWBASE; CUR["mode"] = "draft"
    if DRAFT_KIND == "win":
        # ONE pass over a window of guessed tokens (all positions at once): the first is the true next token, the others
        # are what the previous window's pass predicted for those positions. Each pass refines every guess by one step.
        g = np.repeat(np.asarray(nxt, np.int64)[:, None], DRAFT_W, 1)
        if WIN.get("base") == base - DRAFT_M:
            o = WIN["out"]; n = DRAFT_W - DRAFT_M
            if n > 0: g[:, 1: n + 1] = o[:, DRAFT_M: DRAFT_M + n]; g[:, n + 1:] = o[:, -1:]      # o[j] is the guess of the token after the old window's position j
        CUR["drec"] = [None] * NL
        st = body.streams(mx.array(g.astype(np.int32)), fork)
        nx = mx.argmax(lm_head(mixer(st)), axis=-1)
        top = mx.stack([CUR["drec"][i][0] for i in range(NL)], axis=2); w = mx.stack([CUR["drec"][i][1] for i in range(NL)], axis=2)      # (B, W, NL, 8)
        mx.eval(nx, top, w)
        w = np.array(w).astype(np.float64).transpose(1, 0, 2, 3); p = w * w; p /= p.sum(-1, keepdims=True)
        WIN.update(base=base, out=np.array(nx).astype(np.int64))
        CUR["mode"] = "real"; del fork
        DRAFTS.append((base, np.array(top).astype(np.int64).transpose(1, 0, 2, 3), p, g.T.copy()))
        if USE_CHASE: BYBASE[base] = DRAFTS[-1][1:]
        IO["draft_sec"] += time.perf_counter() - t0; IO["draft_tokens"] += DRAFT_W; IO["draft_passes"] = IO.get("draft_passes", 0) + 1
        return
    tokens = mx.array(np.asarray(nxt, np.int32))[:, None]; tops, ps, toks = [], [], []
    for j in range(DRAFT_W):
        CUR["drec"] = [None] * NL
        st = body.streams(tokens, fork)
        nx = mx.argmax(lm_head(mixer(st))[:, -1], axis=-1)
        top = mx.stack([CUR["drec"][i][0][:, 0] for i in range(NL)], axis=1); w = mx.stack([CUR["drec"][i][1][:, 0] for i in range(NL)], axis=1)
        mx.eval(nx, top, w)
        w = np.array(w).astype(np.float64); p = w * w; p /= p.sum(-1, keepdims=True)
        tops.append(np.array(top).astype(np.int64)); ps.append(p); toks.append(np.array(tokens[:, 0]))
        tokens = nx[:, None]
    CUR["mode"] = "real"; del fork
    DRAFTS.append((base, np.stack(tops), np.stack(ps), np.stack(toks)))
    if USE_CHASE: BYBASE[base] = DRAFTS[-1][1:]
    IO["draft_sec"] += time.perf_counter() - t0; IO["draft_tokens"] += DRAFT_W


LEADS = DRAFT_W if USE_DRAFT else 0
score = dict(n=np.zeros(LEADS), rec=np.zeros((B, LEADS)), erec=np.zeros((B, LEADS)), tok=np.zeros((B, LEADS)), pre=np.zeros((B, LEADS)), base=np.zeros((B, LEADS)), nb=np.zeros(LEADS))
PAST = deque(maxlen=max(LEADS, 1))


def score_drafts(t, inputs):
    """How much of token t's actual requests each draft that covers it had predicted, by the draft's lead."""
    act = CUR["act"]; actp = CUR["actp"]
    for j, old in enumerate(reversed(PAST)):          # what was asked for j + 1 tokens ago, offered as the prediction
        hit = (act[:, :, :, None] == old[:, :, None, :]).any(-1); score["base"][:, j] += (hit * actp).sum(axis=(1, 2)) / NL; score["nb"][j] += 1
    PAST.append(act)
    for base, top, p, toks in DRAFTS:
        j = t - base - 1
        if 0 <= j < top.shape[0]:
            hit = (act[:, :, :, None] == top[j][:, :, None, :]).any(-1)                   # (B, NL, 8): actual request was predicted
            score["n"][j] += 1; score["rec"][:, j] += hit.mean(axis=(1, 2)); score["erec"][:, j] += (hit * actp).sum(axis=(1, 2)) / NL
            score["tok"][:, j] += toks[j] == inputs
            score["pre"][:, j] += (toks[1: j + 1] == CUR["hist"][t - j + 1: t + 1]).all(axis=0) if j else 1.0      # every guessed token up to here was the actual one


def make_mems():
    return [[LayerMemory(CAP, a["mu"], a["nu"], a["trust"], a["wthr"]) for _ in range(NL)] for a in ARMS]


def step(tokens, cache):
    """One token for every row: the log-probabilities of the next token, (B, vocabulary), not yet evaluated."""
    CUR["act"] = np.zeros((B, NL, K), np.int64); CUR["actp"] = np.zeros((B, NL, K))
    if USE_CHASE: chase_begin(CUR["t"])
    st = body.streams(mx.array(np.asarray(tokens, np.int32))[:, None], cache)
    CUR["st"] = st[:, -1]
    lg = lm_head(mixer(st))[:, -1].astype(mx.float32)
    return lg - mx.logsumexp(lg, axis=-1, keepdims=True)


res = {a["name"]: dict(reads=0, energy=0.0, forced=0, tokens=0, texts=[]) for a in ARMS}
T0 = time.time()

XR = next((r for r, a in enumerate(ARMS) if a["mu"] == INF), None)
TM = os.environ.get("TMFILE", OUT + "/ra_exact_tm.npz"); ZF = os.environ.get("ZFILE", OUT + "/ra_exact.npz")
SAVE_SET = os.environ.get("SAVE_SET")
REF = os.environ.get("REF", "tm" if os.path.exists(TM) else "row")
SAVE_EXACT = bool(os.environ.get("SAVE_EXACT")); SAVED = {}
if MODE == "text":
    ZT = dict(np.load(TM)) if os.path.exists(TM) else {}
    Z = np.load(ZF); names = [k[:-4] for k in Z.files if k.endswith("/ids")]
    print(f"reference: {REF}", flush=True)
    if ONLY: names = [n for n in names if n in ONLY.split(",")]
    for n in names:
        ids_n = Z[n + "/ids"].astype(np.int64)
        if LIMIT: ids_n = ids_n[:LIMIT]
        T = len(ids_n)
        if n + "/top" in ZT: ORA["top"] = ZT[n + "/top"].astype(np.int64); ORA["p"] = ZT[n + "/p"].astype(np.float64)
        else: w = Z[n + "/w"].astype(np.float64); p = w * w; ORA["top"] = Z[n + "/top"].astype(np.int64); ORA["p"] = p / p.sum(-1, keepdims=True)
        LM = None; lmk = lmd = 0.0; rts = []; rps = []
        if REF == "row" and os.environ.get("LMCHECK"):
            lg = lm_head(mixer(mx.array(Z[n + "/st"][:T]).view(mx.bfloat16)[:, None]))[:, 0].astype(mx.float32); LM = lg - mx.logsumexp(lg, axis=-1, keepdims=True); mx.eval(LM); del lg
        LE = PE = None
        if REF != "row":
            src = ZT[n + "/st"] if REF == "tm" else Z[n + "/st"]
            lg = lm_head(mixer(mx.array(src[:T]).view(mx.bfloat16)[:, None]))[:, 0].astype(mx.float32)      # one position a row, as a step computes it
            LE = lg - mx.logsumexp(lg, axis=-1, keepdims=True); PE = mx.exp(LE); mx.eval(LE, PE); del lg
        sts = []; PAST.clear()
        cache = model.make_cache(); mems = make_mems(); CUR["mems"] = mems; DRAFTS.clear(); WIN.clear(); CUR["hist"] = np.repeat(ids_n[:, None], B, 1)
        BYBASE.clear()
        for c in CH: c.update(b0=None, pb0=None, pF=-1)
        P0 = max(int(Z[n + "/P"]) - 1, 0) if n + "/P" in Z.files else 0; K0 = max(P0, 16); r0 = [0] * B; e0 = [0.0] * B
        dn = np.zeros((B, T - 1)); kl = np.zeros((B, T)); ag = np.zeros((B, T), bool); same = 0.0
        for t in range(T):
            if t == P0 and P0: r0 = [sum(m.reads for m in mems[r]) for r in range(B)]; e0 = [sum(m.energy for m in mems[r]) for r in range(B)]
            CUR["t"] = t; t1 = time.perf_counter(); CUR["count"] = int(t >= P0)
            lp = step(np.full(B, ids_n[t]), cache)
            le, pe = (lp[XR], mx.exp(lp[XR])) if REF == "row" else (LE[t], PE[t])
            kl_t = (pe[None] * (le[None] - lp)).sum(axis=-1); ag_t = mx.argmax(lp, axis=-1) == mx.argmax(le)
            d_t = le[int(ids_n[min(t + 1, T - 1)])] - lp[:, int(ids_n[min(t + 1, T - 1)])]
            sx = CUR["st"][XR].view(mx.uint16) if SAVE_EXACT else kl_t
            mx.eval(kl_t, ag_t, d_t, sx)
            if t + 1 < T: dn[:, t] = np.array(d_t)
            if SAVE_EXACT: sts.append(np.array(sx)); rts.append(CUR["act"][XR].astype(np.int16)); rps.append(CUR["actp"][XR].astype(np.float32))
            if LM is not None:
                lmk += ((mx.exp(LM[t]) * (LM[t] - lp[XR])).sum()).item() if t >= 16 else 0.0
                lmd += (LM[t, int(ids_n[t + 1])] - lp[XR, int(ids_n[t + 1])]).item() if t + 1 < T else 0.0
            kl[:, t] = np.array(kl_t); ag[:, t] = np.array(ag_t)
            same += (CUR["act"][:, :, :, None] == ORA["top"][t][None, :, None, :]).any(-1).mean(axis=(1, 2))
            IO["step_sec"] += time.perf_counter() - t1; IO["steps"] += 1
            if USE_DRAFT:
                if t >= P0: score_drafts(t, np.full(B, ids_n[t]))
                if t + 1 < T and (t + 1) % DRAFT_M == 0: run_draft(cache, np.full(B, ids_n[t + 1]), t)
            if IO["steps"] % 256 == 0: guard(f"{n} token {t} ({time.time()-T0:.0f}s)")
        for r, a in enumerate(ARMS):
            o = res[a["name"]]; rd = sum(m.reads for m in mems[r]) - r0[r]; en = sum(m.energy for m in mems[r]) - e0[r]; fo = sum(m.forced for m in mems[r])
            o["reads"] += rd; o["energy"] += en; o["forced"] += fo; o["tokens"] += T - P0
            o["texts"].append(dict(name=n, T=T - P0, reads=rd, energy=en, dsum=float(dn[r, P0:].sum()), dn=T - 1 - P0, kl=float(kl[r, K0:].mean()), agree=float(ag[r, K0:].mean()), same=float(same[r] / T)))
        if SAVE_EXACT: SAVED[n + "/st"] = np.stack(sts); SAVED[n + "/top"] = np.stack(rts); SAVED[n + "/p"] = np.stack(rps)
        if LM is not None:
            LMS = globals().setdefault("LMS", []); LMS.append((lmk, lmd, T)); del LM
            print(f"   exact token by token against exact a layer at a time, so far: KL {sum(x[0] for x in LMS)/sum(x[2]-16 for x in LMS):.4f}, log-loss difference {sum(x[1] for x in LMS)/sum(x[2]-1 for x in LMS):+.4f}", flush=True)
        del LE, PE, cache; mx.clear_cache()
        print(f"{n}: {T} tokens, {time.time()-T0:.0f}s so far | " + " | ".join(f"{a['name']} {res[a['name']]['texts'][-1]['reads']/(T-P0):.1f} reads {res[a['name']]['texts'][-1]['dsum']/(T-1-P0):+.3f}" for a in ARMS), flush=True)

else:
    prompts = json.load(open(os.environ.get("PROMPTS", OUT + "/ra_prompts.json")))
    if ONLY: prompts = {k: v for k, v in prompts.items() if k in ONLY.split(",")}
    GEN = int(os.environ.get("GEN", "256")); TEMP = float(os.environ.get("TEMP", "0")); rng = np.random.default_rng(int(os.environ.get("SEED", "0")))
    by = {a["name"]: r for r, a in enumerate(ARMS)}
    follow = np.array([by[a.get("follow", a["name"])] for a in ARMS]); ref = np.array([by[a.get("ref", a["name"])] for a in ARMS])
    eos = set(tok.encode("<|im_end|>") + tok.encode("<|endoftext|>")) | ({tok.eos_token_id} if tok.eos_token_id is not None else set())
    texts_out = {}
    for n, q in prompts.items():
        pid = np.array(tok.encode(chat(tok, q)), np.int64); P = len(pid)
        cache = model.make_cache(); mems = make_mems(); CUR["mems"] = mems; DRAFTS.clear(); WIN.clear(); PAST.clear()
        BYBASE.clear()
        for c in CH: c.update(b0=None, pb0=None, pF=-1)
        hist = np.zeros((P + GEN, B), np.int64); hist[:P] = pid[:, None]; CUR["hist"] = hist
        kl = []; ag = []; dn = []; r0 = e0 = None; made = 0; sts = []; rts = []; rps = []
        for t in range(P + GEN):
            CUR["t"] = t; t1 = time.perf_counter(); CUR["count"] = int(t >= P - 1)
            lp = step(hist[t], cache)
            if SAVE_SET: sts.append(CUR["st"][XR].view(mx.uint16))
            if t < P - 1:
                mx.eval(lp); nxt = np.full(B, pid[t + 1])
            else:
                if t == P - 1: r0 = [sum(m.reads for m in mems[r]) for r in range(B)]; e0 = [sum(m.energy for m in mems[r]) for r in range(B)]
                if TEMP > 0:
                    gum = mx.array(rng.gumbel(size=(B, lp.shape[-1])).astype(np.float32)); ch = mx.argmax(lp / TEMP + gum, axis=-1)
                else: ch = mx.argmax(lp, axis=-1)
                ch = ch[mx.array(follow)]                                                # the token each row takes next
                lr = lp[mx.array(ref)]
                kl_t = (mx.exp(lr) * (lr - lp)).sum(axis=-1); ag_t = mx.argmax(lp, axis=-1) == mx.argmax(lr, axis=-1)
                d_t = mx.take_along_axis(lr, ch[:, None], axis=-1)[:, 0] - mx.take_along_axis(lp, ch[:, None], axis=-1)[:, 0]
                mx.eval(ch, kl_t, ag_t, d_t); nxt = np.array(ch).astype(np.int64)
                kl.append(np.array(kl_t)); ag.append(np.array(ag_t)); dn.append(np.array(d_t)); made += 1
            if SAVE_SET: sts[-1] = np.array(sts[-1]); rts.append(CUR["act"][XR].astype(np.int16)); rps.append(CUR["actp"][XR].astype(np.float32))
            IO["step_sec"] += time.perf_counter() - t1; IO["steps"] += 1
            if USE_DRAFT: score_drafts(t, hist[t])
            if t + 1 == P + GEN or (t >= P - 1 and any(int(nxt[r]) in eos for r in set(follow.tolist()))): break
            hist[t + 1] = nxt
            if USE_DRAFT and (t + 1) % DRAFT_M == 0: run_draft(cache, nxt, t)
            if IO["steps"] % 256 == 0: guard(f"{n} token {t} ({time.time()-T0:.0f}s)")
        if SAVE_SET: SAVED[n + "/ids"] = hist[: len(sts), XR].copy(); SAVED[n + "/P"] = np.array(P); SAVED[n + "/st"] = np.stack(sts); SAVED[n + "/top"] = np.stack(rts); SAVED[n + "/p"] = np.stack(rps)
        kl = np.array(kl); ag = np.array(ag); dn = np.array(dn); G = made
        for r, a in enumerate(ARMS):
            o = res[a["name"]]; rd = sum(m.reads for m in mems[r]) - r0[r]; en = sum(m.energy for m in mems[r]) - e0[r]
            o["reads"] += rd; o["energy"] += en; o["tokens"] += G
            o["texts"].append(dict(name=n, T=G, reads=rd, energy=en, dsum=float(dn[:, r].sum()), dn=G, kl=float(kl[:, r].mean()), agree=float(ag[:, r].mean()), same=0.0))
            texts_out[f"{n}|{a['name']}"] = tok.decode(hist[P: P + G, r].tolist())
        del cache; mx.clear_cache()
        print(f"{n}: prompt {P}, generated {G}, {time.time()-T0:.0f}s so far | " + " | ".join(f"{a['name']} {res[a['name']]['texts'][-1]['reads']/max(G,1):.1f} reads kl {res[a['name']]['texts'][-1]['kl']:.3f}" for a in ARMS), flush=True)
    json.dump(texts_out, open(f"{OUT}/{TAG}_texts.json", "w"), indent=1, ensure_ascii=False)

if SAVE_SET and SAVED:
    np.savez(SAVE_SET, **SAVED); print(f"saved a text set of {len(prompts)} generations to {SAVE_SET}", flush=True)
elif SAVE_EXACT and SAVED:
    old = dict(np.load(TM)) if os.path.exists(TM) else {}
    old.update(SAVED); np.savez(TM, **old); print(f"saved the exact arm's streams of {len(SAVED)} texts", flush=True)
out = {}
print("arm | reads per token | energy skipped per cell | log-loss increase +- SE over texts | KL | same top token | same experts as exact", flush=True)
for a in ARMS:
    o = res[a["name"]]; tx = o["texts"]; sums = np.array([x["dsum"] for x in tx]); lens = np.array([x["dn"] for x in tx], float); m = sums.sum() / lens.sum()
    se = np.sqrt(len(lens) / max(len(lens) - 1, 1) * ((sums - m * lens) ** 2).sum()) / lens.sum()
    wt = np.array([x["T"] for x in tx], float)
    klm = float((np.array([x["kl"] for x in tx]) * wt).sum() / wt.sum()); agm = float((np.array([x["agree"] for x in tx]) * wt).sum() / wt.sum())
    kls = np.array([x["kl"] for x in tx]); kse = float(kls.std(ddof=1) / np.sqrt(len(kls))) if len(kls) > 1 else 0.0
    out[a["name"]] = dict(arm={k: (v if v != INF else "inf") for k, v in a.items()}, reads=o["reads"] / o["tokens"], energy=o["energy"] / o["tokens"] / NL, forced=o["forced"] / o["tokens"],
                          dnll=float(m), se=float(se), kl=klm, kl_se=kse, agree=agm, same=float(np.mean([x["same"] for x in tx])), tokens=o["tokens"], texts=tx)
    print(f"   {a['name']:22s} | {out[a['name']]['reads']:6.1f} | {out[a['name']]['energy']:.3f} | {m:+.4f} +- {se:.4f} | {klm:.4f} +- {kse:.4f} | {100*agm:.1f}% | {100*out[a['name']]['same']:.1f}%", flush=True)
if USE_DRAFT and score["n"].sum():
    nn = np.maximum(score["n"], 1)
    out["_draft"] = dict(kind=DRAFT_KIND, W=DRAFT_W, M=DRAFT_M, n=score["n"].tolist(), recall=(score["rec"] / nn).tolist(), energy_recall=(score["erec"] / nn).tolist(), token=(score["tok"] / nn).tolist(), prefix=(score["pre"] / nn).tolist(),
                         past=(score["base"] / np.maximum(score["nb"], 1)).tolist())
    print("run-ahead: share of a token's actual requests that the draft had predicted (energy-weighted), and the draft's token being the actual one, by lead", flush=True)
    for r, a in enumerate(ARMS):
        print(f"   {a['name']:22s} requests " + " ".join(f"{100*v:3.0f}" for v in score["erec"][r] / nn) + "  | token " + " ".join(f"{100*v:3.0f}" for v in score["tok"][r] / nn)
              + "  | requests of j+1 tokens ago " + " ".join(f"{100*v:3.0f}" for v in score["base"][r] / np.maximum(score["nb"], 1)), flush=True)
if USE_CHASE:
    out["_chase"] = {a["name"]: dict(rho=a["rho"], w=a["w"], restarts=CH[r]["restarts"], steps=CH[r]["n"], right=CH[r]["cons"] / max(CH[r]["n"], 1), lead=CH[r]["lead"] / max(CH[r]["n"], 1)) for r, a in enumerate(ARMS) if a["pred"] == "chase"}
    for k, v in out["_chase"].items(): print(f"   chase {k}: rho {v['rho']}, guess right at {100*v['right']:.0f}% of tokens, mean lookahead {v['lead']:.2f} tokens of {v['w']}", flush=True)
out["_io"] = dict(IO, wall=time.time() - T0)
print(f"read from the SSD: {IO['experts']} experts, {IO['bytes']/1e9:.1f} GB in {IO['sec']:.0f}s ({IO['bytes']/1e9/max(IO['sec'],1e-9):.2f} GB/s, {IO['sec']/max(IO['experts'],1)*1e3:.2f} ms an expert); "
      f"steps {IO['steps']} in {IO['step_sec']:.0f}s ({IO['step_sec']/max(IO['steps'],1)*1e3:.0f} ms each, reads included); drafts {IO['draft_tokens']} tokens in {IO['draft_sec']:.0f}s", flush=True)
json.dump(out, open(f"{OUT}/{TAG}.json", "w"), indent=1)
guard("end")
