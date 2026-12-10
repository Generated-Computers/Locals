"""ZAYA1.5-8B-Diffusion in the engine: its own drafts as the engine's draft model, and a pass in kernels.

The model drafts for itself (locals/models/zaya.py): a pass of the only running request feeds its last token and
the drafts made from a canvas of mask tokens an earlier pass ran, and runs a new canvas where the held one is used
up. The engine's own verification keeps the drafts the model would have written and takes the others back, so the
text is what one-token steps write. ``SingleForward`` is the model's ``mtp`` (what the engine calls a model's
draft model): it holds a request's canvas, makes the drafts from it, and counts whether drafting pays.

``Fast`` is a pass of a few rows (a decoding step, a pass with drafts and a canvas, a batch's step) through
kernels: the modules' computation in far fewer operations.

Only ZAYA takes these paths: ``fuse_model`` sends a ``zaya`` model here, and the engine asks ``single_forward``
whether a model's draft model is one of these.
"""

from __future__ import annotations

import os
from typing import List, Optional

import mlx.core as mx
from mlx_lm.models.cache import ArraysCache, BatchKVCache

from .models import zaya


def is_zaya(model) -> bool:
    return type(model).__module__.rsplit(".", 1)[-1] == "zaya"


class SingleForward:
    """The draft side of single-forward decoding for the request running alone.

    ``rows``: the canvas's mask tokens (the release's block: 16). ``count``: the drafts a pass verifies at most
    (7: what a canvas can still give after 7 kept drafts and the token after them). ``scale``: what the draft
    logits are divided by before a draft is drawn and verified.

    A canvas row predicts the token at its own position, so a canvas serves until the text has passed its rows:
    with ``reuse`` a pass runs a new one only when the held one could not give the pass after it a draft (the
    release's own servers run one every pass; rows further from their anchor are staler and kept less often, and
    a canvas costs this Mac's GPU twice what a pass's text rows do). ``reuse`` off: a canvas every pass.

    Drafting pays where the text is predictable. A request's passes are weighed in steps of one token (the tokens
    they committed against what they cost): while they lose, the request goes on a token a step and tries again
    after ``pause`` tokens, twice as many each time in a row."""

    single_forward = True
    _fold = True  # (the engine's sign that a draft model is ready)
    cache_entries = 0  # no cache of its own: the canvas reads the model's

    def __init__(self, model, rows: Optional[int] = None, count: Optional[int] = None, scale: Optional[float] = None):
        block = model.args.single_forward or {}
        self.model = model
        self.rows = int(rows or block.get("block_size", 16))
        self.count = int(count if count is not None else (self.rows - 2) // 2)
        self.scale = float(scale or block.get("draft_temperature_scale", zaya.DRAFT_SCALE))
        self.min_p = 0.0
        self.reuse = True
        self.first, self.pause, self.most = 16, 64, 1024  # tokens before the first try, and between tries that lose
        self.slack = 1.5  # steps a run of passes may lose before it pauses
        self.token_cost, self.canvas_cost, self.draft_cost = DRAFT_TOKEN_COST, CANVAS_COST, DRAFT_COST
        self.token_slope, self.canvas_slope = TOKEN_SLOPE, CANVAS_SLOPE
        self._ctx = 0.0  # thousands of tokens in the cache (a row's attention costs more with them)
        self._held = None  # (the request, the position of the canvas's anchor, the canvas)
        self._asked = None

    @staticmethod
    def _at(cache) -> int:
        return int(cache[0]._idx)

    def due(self, r) -> bool:
        """Whether the request may draft now (the engine asks before it leaves its one-token steps for a pass)."""
        return len(r.out) >= max(self.first, getattr(r, "sf_resume", 0))

    def _row(self, r, cache) -> int:
        """The held canvas's row for the first draft after the cache's tokens; 0 without one."""
        h = self._held
        if h is None or h[0] is not r:
            return 0
        row = self._at(cache) - h[1]
        return row if 1 <= row < h[2].shape[0] else 0

    def ready(self, r, cache) -> bool:
        return self._row(r, cache) > 0

    def wants(self, r, cache, fed: int) -> bool:
        """Whether a pass that feeds ``fed`` tokens should run a new canvas: none is held, or (were all of the
        pass's drafts kept) the held one would have no row left for the next pass."""
        row = self._row(r, cache)
        return not self.reuse or not row or row + fed >= self.rows

    def before(self, r, cache, anchor: int) -> None:
        """The next pass of the body runs a canvas after its token at index ``anchor``."""
        self._asked = (r, self._at(cache) + anchor)
        self.model.model.ask_canvas(self.rows, anchor)

    def after(self, r) -> None:
        """A pass with a canvas was made: its canvas makes the next drafts."""
        canvas = self.model.model.canvas_hidden
        if self._asked is not None and self._asked[0] is r and canvas is not None:
            self._held = (r, self._asked[1], canvas[0])
        self._asked = None

    def at(self, cache) -> None:
        """The costs below are for a cache of this many tokens."""
        self._ctx = self._at(cache) / 1000.0

    def token(self) -> float:
        """What a row more in a pass costs, in steps."""
        return self.token_cost + self.token_slope * self._ctx

    def cost(self, canvas: bool) -> float:
        """What a pass's drafts cost besides their rows, in steps: making them, and the canvas where it ran one."""
        return self.draft_cost + (self.canvas_cost + self.canvas_slope * self._ctx if canvas else 0.0)

    def seen(self, r, drafted: int, kept: int, canvas: bool) -> None:
        """A pass verified ``drafted`` of this model's drafts and kept ``kept``: the request's run of passes goes
        on while it gains on one-token steps, and pauses when it has lost more than ``slack`` steps."""
        run = getattr(r, "sf_run", 0.0) + kept - self.token() * drafted - self.cost(canvas)
        n = getattr(r, "sf_passes", 0) + 1
        if run < -self.slack:
            wait = getattr(r, "sf_pause", self.pause)
            r.sf_resume, r.sf_pause = len(r.out) + wait, min(self.most, 2 * wait if n <= 2 else self.pause)
            run, n = 0.0, 0
            self._held = None
        r.sf_run, r.sf_passes = run, n

    def primed(self, r) -> None:
        """A pass ran a canvas with no drafts to verify (a run's first): its cost counts against the run."""
        r.sf_run = getattr(r, "sf_run", 0.0) - (self.cost(True) - self.draft_cost)

    def drop(self) -> None:
        self._held = self._asked = None

    def draft_for(self, r, cache, last: int, temp: float, key=None):
        """(the drafts after ``last``, each one's probability times those before it, their logits as drawn from)
        from the held canvas, or None without one. Greedy at temperature 0; else drawn at the request's
        temperature, and the logits are what the verification needs (``verify``)."""
        row = self._row(r, cache)
        if not row:
            return None
        canvas = self._held[2]
        count = min(self.count, canvas.shape[0] - row)
        head = self.model.draft
        base = head.logits(canvas[row: row + count])
        toks, rows, probs, before = [], [], [], mx.array([int(last)])
        keys = mx.random.split(key, count) if key is not None else [None] * count
        for i in range(count):  # (a draft's bias is the draft before it: the chain is built whole, then run once)
            logits = zaya.calibrated(base[i] + head.bias(before)[0], self.scale)
            if temp:
                logits = logits * (1.0 / temp)
                tok = mx.random.categorical(logits, key=keys[i])
            else:
                tok = mx.argmax(logits)
            before = tok.reshape(1).astype(mx.int32)
            toks.append(tok)
            rows.append(logits)
            probs.append(mx.softmax(logits, axis=-1)[tok])
        toks, probs, rows = mx.stack(toks), mx.cumprod(mx.stack(probs)), mx.stack(rows)
        mx.eval(toks, probs, rows) if temp else mx.eval(toks, probs)
        toks, probs = toks.tolist(), probs.tolist()
        n = next((i for i, p in enumerate(probs) if p <= self.min_p), len(toks))
        if not n:
            return None
        return toks[:n], probs[:n], rows[:n]


def verify(lp: mx.array, draft: List[int], q_logits: mx.array, k1=None, k2=None) -> List[int]:
    """The drafts kept and the token after them, for drafts drawn from softmax(``q_logits``) (a row a draft, at the
    request's temperature already) against the request's own log-weights ``lp`` (len(draft) + 1, V), filtered and
    at its temperature: draft d is kept with probability min(1, p(d) / q(d)); the first one refused is replaced by
    a draw from max(p - q, 0), renormalized. Every token then follows p (speculative sampling)."""
    n = len(draft)
    p = mx.softmax(lp, axis=-1)
    q = mx.softmax(q_logits[:n].astype(mx.float32), axis=-1)
    at = mx.array(draft)
    ratio = (p[mx.arange(n), at] / mx.maximum(q[mx.arange(n), at], 1e-30)).tolist()
    u = (mx.random.uniform(shape=(n,)) if k1 is None else mx.random.uniform(shape=(n,), key=k1)).tolist()

    def draw(x):
        return int((mx.random.categorical(x) if k2 is None else mx.random.categorical(x, key=k2)).item())

    for j in range(n):
        if u[j] >= ratio[j]:
            return list(draft[:j]) + [draw(mx.log(mx.maximum(p[j] - q[j], 0.0) + 1e-30))]
    return list(draft) + [draw(lp[n])]


def drafts_ok(model, cache) -> bool:
    """Whether a pass of a few tokens with ``cache`` can be taken back: one text, not padded, its convolution
    states the model's own (they record a pass's tokens when asked: models/zaya.py)."""
    for c in cache:
        if isinstance(c, ArraysCache):
            if c.lengths is not None or c.left_padding is not None or len(c.cache) != 2:
                return False
            if c.cache[0] is not None and c.cache[0].shape[0] != 1:
                return False
        elif not isinstance(c, BatchKVCache):
            return False
    return True


# What a draft costs, in steps of one token (an M4 Pro, the 4/8-bit build: a step 8.0 ms): a row more in a pass
# (1.1 ms of the layers and 0.36 of the output layer), a canvas of 16 rows (18 ms), and making a pass's drafts (the
# canvas rows through the draft head, then the Markov head a draft at a time: 7.6 ms for 7).
DRAFT_TOKEN_COST, CANVAS_COST, DRAFT_COST = 0.18, 2.25, 0.95
# and what 1,000 tokens in the cache add to the first two (every row attends to them: at 20,000 tokens a row more is
# 3.9 ms of a 12 ms step and a canvas 66 ms)
TOKEN_SLOPE, CANVAS_SLOPE = 0.01, 0.17


def bind_draft(model) -> bool:
    """The model's own drafting as its draft model (``model.mtp``); False for a build without the draft heads
    (ZAYA1) or with LOCALS_ZAYA_DRAFT=0: the model then runs a token a step."""
    if not model.args.single_forward or "draft" not in model or os.environ.get("LOCALS_ZAYA_DRAFT", "1") == "0":
        return False
    env = os.environ
    sf = SingleForward(model, rows=int(env.get("LOCALS_ZAYA_ROWS", 0)) or None,
                       count=int(env["LOCALS_ZAYA_DRAFTS"]) if "LOCALS_ZAYA_DRAFTS" in env else None)
    sf.min_p = float(env.get("LOCALS_ZAYA_DRAFT_MIN_P", 0.0))
    sf.reuse = env.get("LOCALS_ZAYA_CANVAS_REUSE", "1") != "0"
    sf.first, sf.pause = int(env.get("LOCALS_ZAYA_FIRST", sf.first)), int(env.get("LOCALS_ZAYA_PAUSE", sf.pause))
    sf.slack = float(env.get("LOCALS_ZAYA_SLACK", sf.slack))
    sf.token_cost = float(env.get("LOCALS_ZAYA_DRAFT_TOKEN_COST", sf.token_cost))
    sf.canvas_cost = float(env.get("LOCALS_ZAYA_CANVAS_COST", sf.canvas_cost))
    sf.draft_cost = float(env.get("LOCALS_ZAYA_DRAFT_COST", sf.draft_cost))
    object.__setattr__(model, "mtp", sf)
    object.__setattr__(model, "draft_token_cost", sf.token_cost)  # (the engine's prompt-lookup drafts weigh it too)
    object.__setattr__(model, "draft_model_cost", sf.cost(True))
    object.__setattr__(model, "draft_min_p", sf.min_p)
    return True


# --- a pass of a few rows in kernels ---------------------------------------------------------------------------------
#
# The model's own modules (locals/models/zaya.py) are many small MLX operations a layer, and a pass of one token spent
# 32 ms of an M4 Pro's time on them (its matrix products alone take 5.5). Here a layer is about 14 operations: three
# kernels of this file (the scaled residual with the norm after it, the convolution with the queries' and keys' norm
# and rotation, the router), MLX's own products for the projections, and locals/moe.py's kernels for the experts,
# where rows that share an expert read it once. What they compute is the modules' computation, in the same order
# where it is cheap to keep it; a float32 sum is not always in MLX's order, so the two differ in a last bit here
# and there (tests/test_zaya.py compares them).

_RESNORM = """
    constexpr int N_READS = 4;
    threadgroup float local_inv_mean[1];
    threadgroup float local_sums[32];
    const uint t = threadgroup_position_in_grid.x;
    const uint lid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const float wt = HAS_W ? float(wts[t]) : 1.0f;
    float hv[N_READS];
    float sq = 0;
    for (int i = 0; i < N_READS; i++) {
        const uint c = lid * N_READS + i;
        T o = out[size_t(t) * D + c];
        if (HAS_W) o = T(float(o) * wt);
        o = T(float(o) + float(hb[c]));
        o = T(float(o) * float(hs[c]));
        const float r = (res[size_t(t) * D + c] + float(rb[c])) * float(rs[c]);
        const float v = float(o) + r;
        res2[size_t(t) * D + c] = v;
        const float x = float(T(v));
        hv[i] = x;
        sq += x * x;
    }
    sq = simd_sum(sq);
    if (sg == 0) local_sums[lane] = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) local_sums[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        sq = simd_sum(local_sums[lane]);
        if (lane == 0) local_inv_mean[0] = metal::precise::rsqrt(sq / D + __EPS__);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = 0; i < N_READS; i++) {
        const uint c = lid * N_READS + i;
        n[size_t(t) * D + c] = T(float(nw[c]) * float(T(hv[i] * local_inv_mean[0])));
    }
"""

# A token's queries, keys and values from its projections and the two tokens' before it (models/zaya.py's CCA and
# Attention.normed): a threadgroup a token and head, a thread an output number. ``idx``: where a row's two tokens
# before it are (a row of ``proj``, or -1 / -2: the state's last / one before last); ``dims``: (rows a text, text
# rows of them: the others are canvas rows). Queries come out (B, heads, rows, HD), keys and values (B, key heads,
# rows, HD); the last text row's threadgroup also writes the state after the pass.
_CCA = """
    constexpr int HEADS = NQ + NKV, GROUP = NQ / NKV, C = HEADS * HD, VH = NKV * HD / 2, P = C + 2 * VH;
    threadgroup float dp[512];
    threadgroup float dc[512];
    threadgroup float ys[512];
    threadgroup float sums[32];
    const uint tg = threadgroup_position_in_grid.x;
    const uint o = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint t = tg / (HEADS + 1), head = tg % (HEADS + 1);
    const uint L = dims[0], S = dims[1];
    const uint b = t / L, l = t % L;
    const int i1 = idx[t * 2], i2 = idx[t * 2 + 1];
    const device T* x0 = proj + size_t(t) * P;
    const device T* x1 = i1 >= 0 ? proj + size_t(i1) * P : win + (size_t(b) * 2 + 1) * C;
    const device T* x2 = i2 >= 0 ? proj + size_t(i2) * P : win + (size_t(b) * 2 + uint(i2 + 2)) * C;
    if (head == HEADS) {
        for (uint j = o; j < 2 * VH; j += HD) {
            T val = x0[C + j];
            if (j >= VH) val = i1 >= 0 ? proj[size_t(i1) * P + C + j] : dly[size_t(b) * VH + (j - VH)];
            v[((size_t(b) * NKV + j / HD) * L + l) * HD + (j % HD)] = val;
        }
        if (l + 1 == S) {
            for (uint j = o; j < C; j += HD) {
                nwin[size_t(b) * 2 * C + j] = x1[j];
                nwin[(size_t(b) * 2 + 1) * C + j] = x0[j];
            }
            for (uint j = o; j < VH; j += HD) ndly[size_t(b) * VH + j] = x0[C + VH + j];
        }
        return;
    }
    const uint c = head * HD + o;
    const float a0 = float(x0[c]), a1 = float(x1[c]), a2 = float(x2[c]);
    const float w0 = float(wd[c * 2]), w1 = float(wd[c * 2 + 1]), bdv = float(bd[c]);
    dp[o] = float(T(w0 * a2 + w1 * a1 + bdv));
    dc[o] = float(T(w0 * a1 + w1 * a0 + bdv));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const device T* wr = wg + (size_t(head) * HD + o) * 2 * HD;
    float y = 0;
    for (int i = 0; i < HD; i++) y += dp[i] * float(wr[i]) + dc[i] * float(wr[HD + i]);
    y += float(bg[c]);
    if (head < NQ) {
        y += 0.5f * (a0 + float(x0[(NQ + head / GROUP) * HD + o]));
    } else {
        float acc = 0;
        for (int g = 0; g < GROUP; g++) acc += 0.5f * (float(x0[((head - NQ) * GROUP + g) * HD + o]) + a0);
        y += acc / GROUP;
    }
    float sq = simd_sum(y * y);
    if (lane == 0) sums[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0;
    for (int i = 0; i < HD / 32; i++) total += sums[i];
    y = y * (__SIZE__ / metal::max(metal::precise::sqrt(total), 1e-12f));
    if (head >= NQ) y = y * float(temp[head - NQ]);
    ys[o] = y;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (o < ROT) {
        const uint HALF = ROT / 2;
        const float ang = float(pos[t]) * freq[o % HALF];
        const float cs = metal::precise::cos(ang), sn = metal::precise::sin(ang);
        y = o < HALF ? y * cs - ys[o + HALF] * sn : y * cs + ys[o - HALF] * sn;
    }
    if (head < NQ) q[((size_t(b) * NQ + head) * L + l) * HD + o] = T(y);
    else k[((size_t(b) * NKV + (head - NQ)) * L + l) * HD + o] = T(y);
"""

# A token's expert and its weight (models/zaya.py's Router): a threadgroup a token, a thread a hidden unit.
# ``rin``: the token's 2,048 to 256 projection with its bias (MLX's product).
_ROUTER = """
    threadgroup float buf[1024];
    threadgroup float buf2[1024];
    threadgroup float sums[32];
    threadgroup float lg[64];
    const uint t = threadgroup_position_in_grid.x;
    const uint o = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    T s = rin[size_t(t) * RH + o];
    if (HAS_PREV) s = T(float(s) + float(T(float(prev[size_t(t) * RH + o]) * float(rscale[o]))));
    state[size_t(t) * RH + o] = s;
    const float x = float(s);
    float sq = simd_sum(x * x);
    if (lane == 0) sums[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0;
    for (int i = 0; i < RH / 32; i++) total += sums[i];
    buf[o] = float(T(float(nw[o]) * float(T(x * metal::precise::rsqrt(total / RH + __EPS__)))));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float root2 = float(T(1.4142135623730951f));
    float acc = 0;
    const device T* r1 = w1 + size_t(o) * RH;
    for (int i = 0; i < RH; i++) acc += buf[i] * float(r1[i]);
    acc = float(T(acc + float(b1[o])));
    buf2[o] = float(T(float(T(acc * float(T(1.0f + float(T(erf(float(T(acc / root2))))))))) / 2.0f));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    acc = 0;
    const device T* r2 = w2 + size_t(o) * RH;
    for (int i = 0; i < RH; i++) acc += buf2[i] * float(r2[i]);
    acc = float(T(acc + float(b2[o])));
    buf[o] = float(T(float(T(acc * float(T(1.0f + float(T(erf(float(T(acc / root2))))))))) / 2.0f));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (o < CLS) {
        acc = 0;
        const device T* ro = wo + size_t(o) * RH;
        for (int i = 0; i < RH; i++) acc += buf[i] * float(ro[i]);
        lg[o] = float(T(acc));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (o == 0) {
        float m = lg[0];
        for (int i = 1; i < CLS; i++) m = metal::max(m, lg[i]);
        float z = 0;
        for (int i = 0; i < CLS; i++) z += metal::precise::exp(lg[i] - m);
        uint best = 0;
        float top = -1e30f, wbest = 0;
        for (int i = 0; i < CLS; i++) {
            const float pr = metal::precise::exp(lg[i] - m) / z;
            if (pr + bal[i] > top) { top = pr + bal[i]; best = i; wbest = pr; }
        }
        const bool skip = best == CLS - 1;
        pick[t] = skip ? 0u : best;
        wt[t] = T(skip ? 0.0f : wbest);
    }
"""

_kernels: dict = {}
MAX_ROWS = 32  # rows of a pass the kernels take (a decoding pass has 24 at most; a prompt goes through the modules)
USE_KERNELS = os.environ.get("LOCALS_ZAYA_KERNELS", "1") != "0"


def _erf_header() -> Optional[str]:
    """MLX's own erf for Metal (its GELU's), read from the installed package: the router's activations then round
    as the modules'. None where the package does not ship its kernel headers (the router then runs as modules)."""
    if "erf" not in _kernels:
        from pathlib import Path

        folder = Path(mx.__file__).parent / "include" / "mlx" / "backend" / "metal" / "kernels"
        try:
            text = "".join(line for name in ("expm1f.h", "erf.h") for line in (folder / name).read_text().splitlines(True)
                           if not line.lstrip().startswith(("#include", "#pragma")))
        except OSError:
            text = None
        _kernels["erf"] = text
    return _kernels["erf"]


def resnorm(out: mx.array, res: mx.array, scale, weight: mx.array, eps: float, wts: Optional[mx.array] = None):
    """(``res`` scaled plus ``out`` scaled, float32; its RMS norm times ``weight``): ``scale`` a ResidualScaling,
    ``out`` (N, D) in the weights' type, times each row's ``wts`` first where given."""
    key = ("resnorm", float(eps))
    k = _kernels.get(key)
    if k is None:
        k = _kernels[key] = mx.fast.metal_kernel(
            name="locals_zaya_resnorm_%d" % len(_kernels), input_names=["out", "res", "hb", "hs", "rb", "rs", "nw", "wts"],
            output_names=["res2", "n"], source=_RESNORM.replace("__EPS__", "%.9ef" % eps))
    N, D = out.shape
    return k(inputs=[out, res, scale.hidden_states_bias, scale.hidden_states_scale, scale.residual_bias, scale.residual_scale,
                     weight, wts if wts is not None else mx.zeros((1,), dtype=out.dtype)],
             template=[("T", out.dtype), ("D", D), ("HAS_W", int(wts is not None))], grid=(N * (D // 4), 1, 1),
             threadgroup=(D // 4, 1, 1), output_shapes=[(N, D), (N, D)], output_dtypes=[mx.float32, out.dtype])


def cca(proj, win, dly, idx, pos, dims, prep, B: int, L: int):
    """(queries (B, heads, L, HD), keys (B, KV, L, HD), values, the state's window and delayed value after the text
    rows) from a pass's projections (B L, P)."""
    hd, nq, nkv = prep.dims, prep.heads, prep.kv_heads
    key = ("cca", hd)
    k = _kernels.get(key)
    if k is None:
        k = _kernels[key] = mx.fast.metal_kernel(
            name="locals_zaya_cca_%d" % hd, input_names=["proj", "win", "dly", "idx", "pos", "dims", "wd", "bd", "wg", "bg", "temp", "freq"],
            output_names=["q", "k", "v", "nwin", "ndly"], source=_CCA.replace("__SIZE__", "%.9ef" % (hd ** 0.5)))
    C, VH = (nq + nkv) * hd, nkv * hd // 2
    T = proj.dtype
    return k(inputs=[proj, win, dly, idx, pos, dims, prep.wd, prep.bd, prep.wg, prep.bg, prep.temp, prep.freq],
             template=[("T", T), ("NQ", nq), ("NKV", nkv), ("HD", hd), ("ROT", prep.rot)],
             grid=(B * L * (nq + nkv + 1) * hd, 1, 1), threadgroup=(hd, 1, 1),
             output_shapes=[(B, nq, L, hd), (B, nkv, L, hd), (B, nkv, L, hd), (B, 2, C), (B, VH)],
             output_dtypes=[T] * 5)


def route(rin, prev, prep):
    """(the state the next layer's router reads, each row's expert, its weight) from ``rin`` (N, RH)."""
    rh, cls = rin.shape[-1], prep.wo.shape[0]
    key = ("router", float(prep.eps))
    k = _kernels.get(key)
    if k is None:
        k = _kernels[key] = mx.fast.metal_kernel(
            name="locals_zaya_router_%d" % len(_kernels),
            input_names=["rin", "prev", "rscale", "nw", "w1", "b1", "w2", "b2", "wo", "bal"],
            output_names=["state", "pick", "wt"], source=_ROUTER.replace("__EPS__", "%.9ef" % prep.eps), header=_erf_header())
    N, T = rin.shape[0], rin.dtype
    has = prev is not None and prep.rscale is not None
    return k(inputs=[rin, prev if has else rin, prep.rscale if has else prep.rnw, prep.rnw, prep.w1, prep.b1, prep.w2, prep.b2,
                     prep.wo, prep.bal],
             template=[("T", T), ("RH", rh), ("CLS", cls), ("HAS_PREV", int(has))], grid=(N * rh, 1, 1), threadgroup=(rh, 1, 1),
             output_shapes=[(N, rh), (N,), (N,)], output_dtypes=[T, mx.uint32, T])


class Prep:
    """What a layer's kernels read, made once from its modules (``fuse``)."""

    def __init__(self, layer, args):
        from mlx import nn

        att, cc, gate = layer.self_attn, layer.self_attn.qkv_proj, layer.mlp.gate
        self.layer = layer
        self.heads, self.kv_heads, self.dims, self.rot = att.heads, att.kv_heads, att.dims, att.rope_dims
        self.scale = att.scale
        mods = [cc.q_proj, cc.k_proj, cc.v_proj_current, cc.v_proj_delayed]
        self.ok = (all(isinstance(m, nn.QuantizedLinear) and "bias" not in m for m in mods)
                   and len({(m.bits, m.group_size, getattr(m, "mode", "affine")) for m in mods}) == 1
                   and isinstance(att.o_proj, nn.QuantizedLinear) and "bias" not in att.o_proj
                   and self.dims % 32 == 0 and self.dims <= 512 and self.rot % 2 == 0 and self.rot <= self.dims
                   and args.hidden_size % 128 == 0 and args.hidden_size <= 4096
                   and args.router_hidden_size % 32 == 0 and args.router_hidden_size <= 1024 and args.num_experts < 64
                   and _erf_header() is not None)
        if not self.ok:
            return
        self.proj = (mx.concatenate([m.weight for m in mods]), mx.concatenate([m.scales for m in mods]),
                     mx.concatenate([m.biases for m in mods]), mods[0].group_size, mods[0].bits)
        T = mods[0].scales.dtype
        C = (self.heads + self.kv_heads) * self.dims
        self.wd = cc.conv_qk_depthwise.weight.reshape(C, 2).astype(T)
        self.bd = cc.conv_qk_depthwise.bias.astype(T)
        self.wg = mx.contiguous(cc.conv_qk_grouped.weight.reshape(-1, self.dims, self.dims, 2).transpose(0, 1, 3, 2)).astype(T)
        self.bg = cc.conv_qk_grouped.bias.astype(T)
        self.temp = att.qk_norm.temp.astype(T)
        self.freq = 1.0 / (att.theta ** (mx.arange(0, self.rot, 2, dtype=mx.float32) / self.rot))
        self.down_t = mx.contiguous(gate.down_proj.weight.T)
        self.down_b = gate.down_proj.bias
        self.rscale = gate.router_states_scale if "router_states_scale" in gate else None
        mlp = gate.router_mlp
        self.rnw, self.eps = mlp.norm.weight, mlp.norm.eps
        self.w1, self.b1, self.w2, self.b2, self.wo = mlp.fc1.weight, mlp.fc1.bias, mlp.fc2.weight, mlp.fc2.bias, mlp.out_proj.weight
        self.bal = gate.balancing_biases.astype(mx.float32)
        mx.eval(self.proj[:3], self.wd, self.bd, self.wg, self.bg, self.temp, self.freq, self.down_t, self.bal)


def _experts(prep, x, pick, wt):
    """The rows' experts' outputs (N, D), not yet weighted: moe.py's kernels where they take the sizes (rows that
    share an expert read it once), else the module's gather."""
    from . import moe

    ex = prep.layer.mlp.experts
    if moe.USE_EXPERT_KERNELS and x.shape[0] <= MAX_ROWS and _experts_fit(x, ex):
        inds = pick.reshape(-1, 1)
        order = moe.expert_order(inds)
        h = moe.experts_up(x, inds, ex.gate_up_proj, order=order)
        return moe.experts_down(h, inds, wt.reshape(-1, 1), ex.down_proj, order=order, raw=True)
    return ex(x[None], pick[None])[0]


def _experts_fit(x, ex) -> bool:
    from . import moe

    fit = getattr(ex, "_fit", None)
    if fit is None or fit[0] != x.dtype:
        one = x[:1]  # (the kernels' own check counts rows against a limit meant for other models' prompts)
        fit = (x.dtype, hasattr(ex.gate_up_proj, "bits") and moe.experts_fit(one, ex.gate_up_proj, ex.down_proj))
        object.__setattr__(ex, "_fit", fit)
    return fit[1]


class Fast:
    """A pass of up to MAX_ROWS rows through the kernels: ``Body``'s own computation for a cache without padding.
    Returns None for a pass it does not take (a prompt's, rows of different lengths), which the modules then make."""

    def __init__(self, body, args):
        self.body, self.args = body, args
        self.preps = [Prep(layer, args) for layer in body.layers]
        self.ok = all(p.ok for p in self.preps)
        self.hand_over = int(os.environ.get("LOCALS_ZAYA_HAND_OVER", 1))  # layers handed to the GPU at a time (0: the pass whole)
        self.wait_from = int(os.environ.get("LOCALS_ZAYA_WAIT_FROM", 3072))  # cached tokens from which a pass waits for the last
        self.chunk_from = int(os.environ.get("LOCALS_ZAYA_CHUNK_FROM", 0))  # and from which its rows attend 8 at a time
        self._idx: dict = {}

    def _attend(self, q, keys, values, scale: float, mask, cached: int):
        """Each query head over its key head's keys (MLX takes the two head counts as they are). MLX has a kernel
        of its own for up to 8 query rows; more go through its matrix products, which inside a pass took twice as
        long over 20,000 keys (a pass of 24 rows 169 ms where this takes 100) and no less over 500. So a pass's rows
        attend 8 at a time (``chunk_from``: only past that many cached tokens)."""
        L = q.shape[2]
        if L <= 8 or cached < self.chunk_from:
            return mx.fast.scaled_dot_product_attention(q, keys, values, scale=scale, mask=mask)
        return mx.concatenate([mx.fast.scaled_dot_product_attention(q[:, :, i: i + 8], keys, values, scale=scale,
                                                                    mask=None if mask is None else mask[:, :, i: i + 8])
                               for i in range(0, L, 8)], axis=2)

    @staticmethod
    def _padded(kv) -> bool:
        """Whether any row of a batch's cache is padded on the left (read from the GPU once for a padding array:
        the engine makes a new one when rows join or leave). An unpadded row alone needs no mask over its keys,
        which at 20,000 tokens is half of its attention's time."""
        seen = getattr(kv, "_zaya_pad", None)
        if seen is None or seen[0] is not kv.left_padding:
            seen = (kv.left_padding, bool(mx.max(kv.left_padding).item() > 0))
            kv._zaya_pad = seen
        return seen[1]

    def _plan(self, B: int, S: int, R: int, a: int):
        """Where each row's two tokens before it are, the rows' offsets from their text's position, and which
        earlier rows of the pass a row may attend to: fixed for a pass's shape."""
        key = (B, S, R, a)
        plan = self._idx.get(key)
        if plan is None:
            L = S + R
            idx, off = [], []
            for b in range(B):
                base = b * L
                for l in range(L):
                    if l < S:
                        i1, i2 = (base + l - 1 if l >= 1 else -1), (base + l - 2 if l >= 2 else l - 2)
                        off.append(l)
                    else:
                        r = l - S
                        before = [base + S + j for j in range(r)][::-1] + [base + a] + ([base + a - 1] if a >= 1 else [-1])
                        i1, i2 = before[0], before[1]
                        off.append(a + 1 + r)
                    idx += [i1, i2]
            rel = [l if l < S else a for l in range(L)]  # the last row of the pass a row sees, besides the canvas
            plan = (mx.array(idx, dtype=mx.int32), mx.array(off, dtype=mx.int32), mx.array([L, S], dtype=mx.uint32),
                    mx.array(rel, dtype=mx.int32)[:, None], mx.array([l >= S for l in range(L)])[:, None])
            mx.eval(plan)
            self._idx[key] = plan
        return plan

    def __call__(self, inputs: mx.array, cache, canvas=None):
        body = self.body
        B, S = inputs.shape
        R, a = canvas or (0, 0)
        L = S + R
        if not (USE_KERNELS and self.ok) or B * L > MAX_ROWS or (R and B != 1):
            return None
        kv0, st0 = cache[0], cache[1]
        T = self.preps[0].proj[1].dtype
        for i in range(0, len(cache), 2):
            st = cache[i + 1]
            if st.lengths is not None or st.left_padding is not None:
                return None
        if (st0[0] is not None and st0[0].dtype != T) or getattr(kv0, "_right_padding", None) is not None:
            return None
        a = a % S
        T0 = int(kv0._idx) if hasattr(kv0, "_idx") else int(kv0.offset)
        if self.wait_from and B * T0 >= self.wait_from:
            # A pass writes its keys into the cache's buffers, and a buffer the pass before still holds on the GPU is
            # copied whole instead (the engine queues a step before the last one is done): 20 MB a layer at 20,000
            # tokens, 800 MB a step. From here on a pass waits for the one before it.
            mx.synchronize()
        idx, off, dims, rel, is_canvas = self._plan(B, S, R, a)
        if R:
            inputs = mx.concatenate([inputs, mx.full((B, R), body._mask_token, dtype=inputs.dtype)], axis=1)
        start = zaya.start_of(kv0, B)
        pos = (start[:, None] + off.reshape(B, L)).reshape(-1)
        # what a row attends to: the text before it and itself; a canvas row, the text up to its anchor and the canvas
        pads = getattr(kv0, "left_padding", None)
        if pads is not None and not self._padded(kv0):
            pads = None
        mask = None
        if L > 1 or pads is not None:
            j = mx.arange(T0 + L)[None, None]
            m = (j <= T0 + rel) | (is_canvas & (j >= T0 + S))
            if pads is not None:
                m = m & (j >= pads[:, None, None])
            mask = m[:, None]
        h = (body.embed_tokens(inputs) + body.input_hidden_states_bias) * body.input_hidden_states_scale
        res = h.astype(mx.float32).reshape(B * L, -1)
        n = body.layers[0].input_layernorm(res)
        router, want = None, getattr(st0, "want_states", False)
        last = len(self.preps) - 1
        for i, p in enumerate(self.preps):
            layer, kv, st = p.layer, cache[2 * i], cache[2 * i + 1]
            w, sc, bi, gs, bits = p.proj
            proj = mx.quantized_matmul(n, w, scales=sc, biases=bi, transpose=True, group_size=gs, bits=bits)
            C, VH = (p.heads + p.kv_heads) * p.dims, p.kv_heads * p.dims // 2
            win = st[0] if st[0] is not None else mx.zeros((B, 2, C), dtype=T)
            dly = st[1] if st[1] is not None else layer.self_attn.qkv_proj.first_delayed(B, T)
            q, k, v, nwin, ndly = cca(proj, win, dly, idx, pos, dims, p, B, L)
            if want:
                rows = proj.reshape(B, L, -1)
                st.token_states, st.token_conv = rows[:, :S, C + VH:].swapaxes(0, 1), (win, rows[:, :S, :C])
            st[0], st[1] = nwin, ndly
            keys, values = kv.update_and_fetch(k, v)
            att = self._attend(q, keys, values, p.scale, mask, T0)
            if R:
                kv.trim(R)
            att = att.transpose(0, 2, 1, 3).reshape(B * L, -1)
            res, n = resnorm(layer.self_attn.o_proj(att), res, layer.post_attention_residual_scale,
                             layer.post_attention_layernorm.weight, layer.post_attention_layernorm.eps)
            router, pick, wt = route(mx.addmm(p.down_b, n, p.down_t), router, p)
            nxt = body.layers[i + 1].input_layernorm if i < last else body.norm
            res, n = resnorm(_experts(p, n, pick, wt), res, layer.post_mlp_residual_scale, nxt.weight, nxt.eps, wts=wt)
            if self.hand_over and (i + 1) % self.hand_over == 0 and i < last:
                mx.async_eval(res, n, router)
        return n.reshape(B, L, -1)


def fuse(model) -> int:
    """Prepare a ZAYA model for the engine in place. Returns the number of layers changed."""
    bind_draft(model)
    fast = Fast(model.model, model.args)
    model.model._fast = fast if fast.ok else None
    return len(fast.preps) if fast.ok else 0
