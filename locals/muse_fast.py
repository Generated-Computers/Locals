"""Meta's Muse Glimmer 1.5 in Locals' engine (mlx-lm's own ``muse_glimmer``; ``models/muse_glimmer.py`` is the same
model with a direction adapter).

A dense 30B model whose every token reads all its weights: 12.5 GB of 4-bit codes for the 52 layers and the output
layer, beside 14.8 GB of them in the memory of a 24 GB Mac. So nothing here makes a second copy of a weight, and
the build keeps as little beside the codes as MLX's kernels allow:

* the feed-forward's two input projections stay two matrices (``fuse_model`` joins them into one for other models:
  for this one that wrote 7.8 GB of new buffers beside the model while the old ones were still held, and the Mac
  swapped: 6 tokens/s where the plain modules gave 16);
* a prompt is read through MLX's 4-bit product, never through a dequantized copy of a matrix
  (``kernels._dense_ok``: 266 MB a matrix, and timing the choice alone took the Mac to 1% of its memory free);
* its 4-bit layers are the release's own codes in MLX's groups of 128 (``convert_muse``): 0.9 GB of scales and
  biases, where groups of 64, the only ones the engine's kernels for several requests take
  (``kernels._tunable``), are 1.7 GB. With those, four requests at once left the Mac 7% of its memory free.

So this model's layers in groups of 128 have a class of their own, ``MuseLinear``: MLX's kernel for one to a few
rows, and for more the ``fragh`` kernel (``qmv_frag.launch_h`` with ``GS=128``: the same kernel, which reads each
weight once for all rows, its scales indexed by groups of 128; its outputs are those of groups of 64 bit for bit).
Which of the two computes a shape at a number of rows is timed as the model loads (``prepare``, a few seconds; a
small model's as its rows come, ``_pick``): on an M4 Pro the feed-forward's matrices go to ``fragh`` from 4 rows (0.65 ms against 0.75, and
0.70 against 1.30 at 8), attention's from 5 or 6, and the keys' and values' 256 outputs stay on MLX's.
``LOCALS_MUSE_KERNELS=0``: MLX's kernel at every number of rows. A build in groups of 64 (mlx-community's
conversion of the bfloat16 release) is routed and tuned as any model's.

The model's logits are its output layer's times ``output_multiplier`` and then capped (``kernels.post_logits``).
"""

from __future__ import annotations

import os
import time

import mlx.core as mx
import mlx.nn as nn

PROMPT_CACHE_BYTES = 1 << 29
GROUP = 128  # the build's groups (convert_muse.GS)
FIRST_ROWS = 3  # (one and two rows are MLX's: 0.43 and 0.49 ms where fragh's eight-row tile is 0.65)
MAX_ROWS = 32  # qmv_frag's most
PREPARE_FROM = 1024  # a model of this width or more is timed as it loads (a test's small one: as its rows come)
_CANDIDATES = ((4, 2, 1), (2, 2, 1), (2, 4, 1))  # fragh's (tiles a simdgroup, simdgroups a threadgroup, splits)
_PICKED: dict = {}  # (N, K, rows) -> fragh's launch, or None for MLX's kernel


def is_muse(model) -> bool:
    return type(getattr(model, "language_model", model)).__module__.rsplit(".", 1)[-1] == "muse_glimmer"


def _us(f, reps: int = 4, rounds: int = 3) -> float:
    mx.eval(f())
    best = float("inf")
    for _ in range(rounds):
        t0 = time.perf_counter()
        for _ in range(reps):
            mx.eval(f())
        best = min(best, (time.perf_counter() - t0) / reps)
    return best * 1e6


def _timed(mod, M: int, K: int, tilings, reps: int = 4, rounds: int = 3):
    """(MLX's kernel's microseconds, the fastest of ``tilings`` of ``fragh`` that computes the same to float16's
    rounding and its microseconds, or None) for ``M`` rows of this layer."""
    from . import qmv_frag

    N = mod["weight"].shape[0]
    w, sc, bi = mod["weight"], mod["scales"], mod["biases"]
    x = mx.random.normal((M, K), key=mx.random.key(M * 131 + K)).astype(mx.float16)  # (not the global random state)

    def stock():
        return mx.quantized_matmul(x, w, sc, bi, transpose=True, group_size=GROUP, bits=4)

    ref = stock().astype(mx.float32)
    tol = 0.05 * (1.0 + float(mx.max(mx.abs(ref))))
    base, best = _us(stock, reps, rounds), None
    for c in tilings:
        if not qmv_frag.supported(M, K, N, c[0], c[2]):
            continue
        try:
            f = qmv_frag.launch_h(M, K, N, mx.float16, *c, GS=GROUP)
            if not (float(mx.max(mx.abs(f(x, w, sc, bi).astype(mx.float32) - ref))) <= tol):  # (a NaN fails too)
                continue
            t = _us(lambda: f(x, w, sc, bi), reps, rounds)
        except Exception:  # noqa: BLE001  # (a tiling this GPU does not compile: MLX's kernel)
            continue
        if best is None or t < best[2]:
            best = (c, f, t)
    return base, best


def _pick(mod, M: int, K: int):
    """The kernel for ``M`` rows of this layer's shape: ``fragh``'s launch where one of its tilings is at least a
    twentieth faster than MLX's kernel on this GPU, else None. Timed here unless ``prepare`` has."""
    key = (mod["weight"].shape[0], K, M)
    if key in _PICKED:
        return _PICKED[key]
    best = None
    if os.environ.get("LOCALS_MUSE_KERNELS", "1") != "0" and FIRST_ROWS <= M <= MAX_ROWS:
        base, got = _timed(mod, M, K, _CANDIDATES)
        if got is not None and got[2] < 0.95 * base:
            best = got[1]
    _PICKED[key] = best
    return best


def prepare(model) -> dict:
    """Each of the model's layer shapes timed at every number of rows from ``FIRST_ROWS`` to ``MAX_ROWS``, once, as
    the model loads (a few seconds), so that no request waits for a timing: the tiling is chosen at 8 rows, then
    MLX's kernel and that tiling are timed at each number of rows. Returns {(N, K): the rows that go to ``fragh``}."""
    if os.environ.get("LOCALS_MUSE_KERNELS", "1") == "0":
        return {}
    shapes = {}
    for _, m in model.named_modules():
        if type(m) is MuseLinear:
            shapes.setdefault((m["weight"].shape[0], m["weight"].shape[1] * 8), m)
    found = {}
    for (N, K), mod in shapes.items():
        _, got = _timed(mod, 8, K, _CANDIDATES)
        rows = []
        for M in range(FIRST_ROWS, MAX_ROWS + 1):
            if (N, K, M) in _PICKED:
                continue
            best = None
            if got is not None:
                base, one = _timed(mod, M, K, (got[0],), reps=2, rounds=2)
                if one is not None and one[2] < 0.95 * base:
                    best = one[1]
                    rows.append(M)
            _PICKED[(N, K, M)] = best
        found[(N, K)] = rows
    mx.clear_cache()
    return found


def _rows(self, x: mx.array) -> mx.array:
    K = x.shape[-1]
    M = x.size // K
    f = _pick(self, M, K) if x.dtype == mx.float16 and FIRST_ROWS <= M <= MAX_ROWS else None
    if f is None:
        return nn.QuantizedLinear.__call__(self, x)
    y = f(x.reshape(M, K), self["weight"], self["scales"], self["biases"])
    return y.reshape(*x.shape[:-1], y.shape[-1])


class MuseLinear(nn.QuantizedLinear):
    """A 4-bit layer of Muse Glimmer's in groups of 128 (no bias): MLX's kernel, or ``fragh`` for the rows it is
    faster at; a padded batch's rows packed as any model's (``kernels.packed_rows``)."""

    def __call__(self, x: mx.array) -> mx.array:
        from .kernels import _maybe_packed

        return _maybe_packed(self, x, _rows)


def fuse(model) -> int:
    """Muse Glimmer's layers as they are loaded (nothing joined, nothing copied), each marked to read prompts
    through MLX's 4-bit product, and those in groups of 128 given their class. Returns the layers changed: 0."""
    for _, m in model.named_modules():
        if isinstance(m, (nn.QuantizedLinear, nn.QuantizedEmbedding)):
            object.__setattr__(m, "_locals_quantized_prefill", True)
        if (type(m) is nn.QuantizedLinear and m.group_size == GROUP and m.bits == 4 and getattr(m, "mode", "affine") == "affine"
                and "bias" not in m and m.get("biases") is not None):
            m.__class__ = MuseLinear
    # the prompt cache where the weights leave no room for the server's own choice (service.py: a 24 GB Mac). A
    # token's keys and values are 53 KB to the window's 2,048 tokens and 13 KB after, so half a GB is several
    # conversations; with 1 GB, eight requests of a thousand tokens each took the Mac to 6% of its memory free
    object.__setattr__(model, "prompt_cache_bytes", PROMPT_CACHE_BYTES)
    # A grammar's token tables are 7 bytes a state a token (inkling.py): over these 202,048 tokens, a JSON schema's
    # hundreds of states are a GB beside the weights. The walk kernel takes each step's mask from the automaton
    # instead (locals/walk.py), as it does for Inkling 2.
    object.__setattr__(model, "walk_constraints", True)
    mx.eval(model.parameters())
    args = getattr(model, "args", None)
    if getattr(args, "hidden_size", 0) >= PREPARE_FROM:
        object.__setattr__(model, "_muse_rows", prepare(model))
    return 0
