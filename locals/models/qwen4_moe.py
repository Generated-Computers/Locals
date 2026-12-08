"""Alibaba's Qwen4-35B-A3B (``model_type: qwen4_moe``), text only, in MLX operations: the reference computation.

What transformers' ``modeling_qwen4_moe.py`` computes for one text, from a build made by ``locals.convert_qwen4``.
Qwen4 is Qwen3.5-MoE's network (three Gated DeltaNet layers to each attention layer, 256 routed experts of which a
token takes 8, and a shared one) with four things of its own:

* **Four residual streams** (hyper-connections). The state is 4 x 2,048 wide. A sublayer reads a mix of the
  streams (each normed, weighted by a low-rank sigmoid gate, averaged) and its output goes back into every stream
  with a weight of its own (``GatedResidual``). There are no other norms, and the output layer reads a last mix.
* **N-gram embeddings** (``PLE``, before layer 1): the token's bigram and trigram, hashed 8 ways each into a table
  of 160 million rows of 128, give 2,048 numbers that are gated by the streams and added to them, with a short
  dilated convolution. The table is 20 GB of the release's 57 billion parameters and is read 16 rows a token, so
  it is no weight here: ``NgramTable`` maps the build's ``ngram.i8`` from the disk and looks the rows up on the CPU.
* **Sparse attention** (``Attention``): a query attends to at most 2,048 earlier tokens, the 512 groups of four an
  indexer scores highest (four small query heads against each group's mean key) and the unfinished group before
  it. Up to 2,051 tokens that is every token, plain causal attention. The keys and values of every token are kept.
* **A drafting head** (``mtp.``), which transformers' code leaves out and so does this file, for now.

The gated delta layers are mlx-lm's, with the output norm's gate a sigmoid where Qwen3.5's is a SiLU.
"""

from __future__ import annotations

import contextlib
import json
import os
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models import qwen3_5
from mlx_lm.models.base import BaseModelArgs
from mlx_lm.models.cache import ArraysCache, KVCache
from mlx_lm.models.qwen3_next import Qwen3NextAttention, Qwen3NextSparseMoeBlock

# (norms the release stores as their distance from 1: every one but the gated delta layers' output norm)
ZERO_CENTRED = (".hc_norm.weight", ".norm_key.weight", ".norm_query.weight", ".norm_conv.weight", ".q_norm.weight",
                ".k_norm.weight", ".q_layernorm.weight", ".k_layernorm.weight")
NGRAM_CONSTS = ("layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes")


@dataclass
class TextArgs(BaseModelArgs):
    model_type: str = "qwen4_moe_text"
    hidden_size: int = 2048
    num_hidden_layers: int = 40
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: int = 256
    linear_num_value_heads: int = 32
    linear_num_key_heads: int = 16
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_conv_kernel_dim: int = 4
    num_experts: int = 256
    num_experts_per_tok: int = 8
    moe_intermediate_size: int = 512
    shared_expert_intermediate_size: int = 512
    norm_topk_prob: bool = True
    layer_types: List[str] = field(default_factory=list)
    full_attention_interval: int = 4
    hc_count: int = 4
    hc_lowrank: int = 256
    ple_layer_ids: List[int] = field(default_factory=lambda: [2])
    ple_embed_dim: int = 2048
    ple_conv_kernel_size: int = 4
    ngram_size: int = 3
    heads_per_ngram: int = 8
    indexer_n_heads: int = 4
    indexer_kv_heads: int = 1
    indexer_head_dim: int = 128
    indexer_budget: int = 2048
    indexer_compress_ratio: int = 4
    vocab_size: int = 248320
    eos_token_id: Any = 248044
    rms_norm_eps: float = 1e-6
    attention_bias: bool = False
    partial_rotary_factor: float = 0.25
    rope_theta: float = 10000000.0
    rope_scaling: Optional[Dict[str, Any]] = None
    rope_parameters: Optional[Dict[str, Any]] = None
    max_position_embeddings: int = 1048576
    output_gate_type: str = "sigmoid"

    def __post_init__(self):
        if self.rope_parameters:
            self.rope_theta = self.rope_parameters.get("rope_theta", self.rope_theta)
            self.partial_rotary_factor = self.rope_parameters.get("partial_rotary_factor", self.partial_rotary_factor)
        if not self.layer_types:
            self.layer_types = ["linear_attention" if (i + 1) % self.full_attention_interval else "full_attention"
                                for i in range(self.num_hidden_layers)]
        if isinstance(self.eos_token_id, list):
            self.eos_token_id = self.eos_token_id[0]


def group_rms(x: mx.array, weight: mx.array, group: int, eps: float) -> mx.array:
    """RMS norm of each ``group`` of the last axis on its own, in float32 (``weight`` as loaded: 1 + the stored)."""
    y = x.astype(mx.float32).reshape(*x.shape[:-1], -1, group)
    y = y * mx.rsqrt(mx.mean(mx.square(y), axis=-1, keepdims=True) + eps)
    return (y.reshape(x.shape) * weight.astype(mx.float32)).astype(x.dtype)


def rotate(x: mx.array, positions: mx.array, dims: int, theta: float) -> mx.array:
    """Rotary positions on the first ``dims`` of the last axis (halves paired, as transformers' rotate_half);
    ``positions`` broadcast against x's axes before the last."""
    half = dims // 2
    inv = 1.0 / (theta ** (mx.arange(0, dims, 2, dtype=mx.float32) / dims))
    ang = positions.astype(mx.float32)[..., None] * inv
    cos, sin = mx.cos(ang), mx.sin(ang)
    xf = x.astype(mx.float32)
    a, b = xf[..., :half], xf[..., half:dims]
    return mx.concatenate([a * cos - b * sin, b * cos + a * sin, xf[..., dims:]], axis=-1).astype(x.dtype)


class Norm(nn.Module):
    """An RMS norm whose weight the build stores as its distance from 1 (``Model.sanitize`` adds it)."""

    def __init__(self, dims: int, group: Optional[int] = None, eps: float = 1e-6):
        super().__init__()
        self.weight = mx.ones((dims,))
        self.group, self.eps = group or dims, eps

    def __call__(self, x: mx.array) -> mx.array:
        return group_rms(x, self.weight, self.group, self.eps)


class GatedResidual(nn.Module):
    """What a sublayer reads of the four streams, and how much of its output each stream takes."""

    def __init__(self, args: TextArgs, combine: bool = True):
        super().__init__()
        self.n, self.dims = args.hc_count, args.hidden_size
        wide = self.n * self.dims
        self.hc_norm = Norm(wide, self.dims, args.rms_norm_eps)
        self.input_mix_weight_down = nn.Linear(wide, args.hc_lowrank, bias=False)
        self.input_mix_weight_up = nn.Linear(args.hc_lowrank, wide, bias=False)
        if combine:
            self.block_inject_weight = nn.Linear(wide, self.n, bias=False)

    def __call__(self, streams: mx.array):
        normed = self.hc_norm(streams)
        mix = mx.sigmoid(self.input_mix_weight_up(nn.silu(self.input_mix_weight_down(normed) / self.n)))
        shape = (*streams.shape[:-1], self.n, self.dims)
        x = (mix.reshape(shape).astype(mx.float32) * normed.reshape(shape).astype(mx.float32)).mean(axis=-2).astype(streams.dtype)
        if "block_inject_weight" not in self:
            return x
        return x, 2 * mx.sigmoid(self.block_inject_weight(normed).astype(mx.float32) / self.n)

    @staticmethod
    def inject(streams: mx.array, out: mx.array, weights: mx.array) -> mx.array:
        """The streams with a sublayer's output added to each by its weight ((..., n))."""
        add = out.astype(mx.float32)[..., None, :] * weights[..., None]
        return (streams.astype(mx.float32) + add.reshape(streams.shape)).astype(streams.dtype)

    def put(self, streams: mx.array, out: mx.array, weights: mx.array) -> mx.array:
        """``inject`` with what ``__call__`` gave as weights (qwen4_fast's kernels take them before the sigmoid)."""
        return self.inject(streams, out, weights)


class SigmoidGatedNorm(nn.Module):
    """The gated delta layer's output norm: RMS norm, then the gate's sigmoid (Qwen3.5: its SiLU)."""

    def __init__(self, dims: int, eps: float):
        super().__init__()
        self.weight, self.eps = mx.ones((dims,)), eps

    def __call__(self, x: mx.array, gate: mx.array) -> mx.array:
        y = mx.fast.rms_norm(x.astype(mx.float32), self.weight.astype(mx.float32), self.eps).astype(x.dtype)
        return (y.astype(mx.float32) * mx.sigmoid(gate.astype(mx.float32))).astype(x.dtype)


class GatedDeltaNet(qwen3_5.GatedDeltaNet):
    def __init__(self, args: TextArgs):
        super().__init__(args)
        if args.output_gate_type == "sigmoid":
            self.norm = SigmoidGatedNorm(self.head_v_dim, args.rms_norm_eps)


def pads_of(cache, rows: int) -> List[int]:
    """Each row's left padding in a KV cache (the engine's batch of rows of different lengths; one text: none)."""
    pad = getattr(cache, "left_padding", None)
    return [0] * rows if pad is None else [int(p) for p in pad.tolist()]


def rows_at(cache, rows: int) -> List[int]:
    """Each row's position in a KV cache, the tokens it has read: mlx-lm's KVCache counts them in ``offset``; a batch
    of rows (BatchKVCache) has ``_idx`` columns, a row's first ones its padding."""
    if cache is None:
        return [0] * rows
    idx = getattr(cache, "_idx", None)
    if idx is None:
        return [int(cache.offset)] * rows
    return [int(idx) - p for p in pads_of(cache, rows)]


class Indexer(nn.Module):
    def __init__(self, args: TextArgs):
        super().__init__()
        self.heads, self.dims = args.indexer_n_heads, args.indexer_head_dim
        self.index_qk_proj = nn.Linear(args.hidden_size, (self.heads + args.indexer_kv_heads) * self.dims, bias=False)
        self.q_layernorm = Norm(self.dims, eps=args.rms_norm_eps)
        self.k_layernorm = Norm(self.dims, eps=args.rms_norm_eps)


class Attention(Qwen3NextAttention):
    """Qwen3.5's gated attention over the tokens its indexer picks: the 512 groups of four tokens whose keys score
    highest for the query among the groups finished before it, and the tokens of the unfinished group.

    ``state``: a KV cache of its own beside the attention's (mlx-lm's KVCache, or the engine's batch of rows). Its
    keys are the indexer's raw key of every token (B, 1, T, 128); its values each finished group's key (the mean of
    the group's four raw keys, normed and rotated at the group's first position) at the group's last token, zeros
    elsewhere. So a text's indexer is cut back, merged with other texts' and padded exactly as its keys and values
    are, by the code that does that for them.

    A token's step past the budget attends to the keys it gathers (2,052 at most), not to every key under a mask: a
    step at 100,000 tokens would read 0.2 GB of keys and values a layer."""

    def __init__(self, args: TextArgs):
        super().__init__(args)
        self.q_norm, self.k_norm = Norm(args.head_dim, eps=args.rms_norm_eps), Norm(args.head_dim, eps=args.rms_norm_eps)
        self.indexer = Indexer(args)
        self.rope_dims, self.theta = int(args.head_dim * args.partial_rotary_factor), args.rope_theta
        self.budget, self.ratio = args.indexer_budget, args.indexer_compress_ratio
        del self.rope

    def _index_queries(self, qk: mx.array, pos: mx.array) -> mx.array:
        """The indexer's queries (B, L, heads, 128) of tokens at ``pos`` (B, L)."""
        ix, B, L = self.indexer, qk.shape[0], qk.shape[1]
        q = ix.q_layernorm(qk[..., : ix.heads * ix.dims].reshape(B, L, ix.heads, ix.dims))
        return rotate(q, pos[:, :, None], self.rope_dims, self.theta)

    def _group_values(self, raw: mx.array, state, first: List[int]) -> mx.array:
        """What the state's values take for tokens whose raw indexer keys are ``raw`` (B, L, 128), each row's first
        at its position ``first``: a group's key at its last token, zeros at the others."""
        B, L, D = raw.shape
        r = self.ratio
        if L < r and all((f + i + 1) % r for f in first for i in range(L)):
            return mx.zeros_like(raw)  # (no group ends here)
        ext = raw
        if state is not None and state.keys is not None:
            idx = getattr(state, "_idx", None)
            idx = int(state.offset) if idx is None else int(idx)
            if idx:
                ext = mx.concatenate([state.keys[:, 0, max(0, idx - (r - 1)): idx], raw], axis=1)
        short = L + r - 1 - ext.shape[1]
        if short:
            ext = mx.concatenate([mx.zeros((B, short, D), dtype=raw.dtype), ext], axis=1)
        wide = ext.astype(mx.float32)
        pooled = sum(wide[:, j: j + L] for j in range(r)) / r  # (the mean of the r keys ending at each token)
        at = mx.array(first)[:, None] + mx.arange(L)
        new = rotate(self.indexer.k_layernorm(pooled.astype(raw.dtype)), at - (r - 1), self.rope_dims, self.theta)
        return mx.where(((at + 1) % r == 0)[..., None], new, mx.zeros_like(new))

    def _store(self, raw: mx.array, state, first: List[int]) -> mx.array:
        """The groups' keys of every token so far (B, 1, T, 128), the state brought up to date."""
        values = self._group_values(raw, state, first)[:, None]
        if state is None:
            return values
        return state.update_and_fetch(raw[:, None], values)[1]

    def _groups(self, gvals: mx.array, rows, pads: List[int], count: int) -> mx.array:
        """The first ``count`` groups' keys of the rows ``rows`` (a slice or an index), (rows, count, 128): a row's
        group j is at its column 4 j + 3 (those not finished yet, or past the keys: any key, masked by the caller)."""
        r, T = self.ratio, gvals.shape[2]
        cols = np.minimum(np.array(pads)[:, None] + np.arange(count)[None] * r + (r - 1), T - 1)
        return mx.take_along_axis(gvals[rows, 0], mx.array(cols)[..., None], axis=1)

    def _scores(self, iq: mx.array, groups: mx.array, finished: mx.array) -> mx.array:
        """Each query's score of each group, (..., L, G): the sum over the indexer's heads of relu(query . key), and
        -inf for a group not finished before the query (``finished`` (..., L): how many are)."""
        dots = iq.astype(mx.float32) @ groups.astype(mx.float32)[..., None, :, :].swapaxes(-1, -2)  # (..., L, heads, G)
        scores = mx.maximum(dots, 0.0).sum(axis=-2) / (self.indexer.dims ** 0.5)
        return mx.where(mx.arange(groups.shape[-2]) < finished[..., None], scores, -mx.inf)

    def _plain(self, first: List[int], pads: List[int], L: int, T: int) -> Optional[mx.array]:
        """Every key up to a query's own and not a row's padding: None where that is every key (one token of texts
        without padding), else booleans (B, 1, L, T)."""
        if L == 1 and not any(pads):
            return None
        cols, pad = mx.arange(T), mx.array(pads)
        own = (pad + mx.array(first))[:, None] + mx.arange(L)
        return ((cols <= own[..., None]) & (cols >= pad[:, None, None]))[:, None]

    def _masks(self, iq: mx.array, gvals: mx.array, first: List[int], pads: List[int], L: int, T: int) -> mx.array:
        """A pass of several tokens with a row past the budget: what each query sees, booleans (B, 1, L, T)."""
        r, take, cols, rows = self.ratio, self.budget // self.ratio, mx.arange(T), []
        for b, (f, p) in enumerate(zip(first, pads)):
            pos = f + mx.arange(L)
            if (f + L) // r <= take:
                rows.append((cols <= (p + pos)[:, None]) & (cols >= p))
                continue
            fin = (pos + 1) // r
            G = max((f + L) // r, take)
            scores = self._scores(iq[b], self._groups(gvals, slice(b, b + 1), [p], G)[0], fin)  # (L, G)
            gid = mx.argpartition(-scores, kth=take - 1, axis=-1)[:, :take]
            chosen = mx.put_along_axis(mx.zeros((L, G), dtype=mx.bool_), gid, mx.array(True), axis=-1) & (scores > -mx.inf)
            wide = mx.repeat(chosen, r, axis=1)[:, : T - p]
            parts = [mx.zeros((L, p), dtype=mx.bool_), wide, mx.zeros((L, T - p - wide.shape[1]), dtype=mx.bool_)]
            tail = (cols >= (p + fin * r)[:, None]) & (cols <= (p + pos)[:, None])
            rows.append(mx.concatenate([a for a in parts if a.shape[1]], axis=1) | tail)
        return mx.stack(rows)[:, None]

    def _selected(self, iq: mx.array, gvals: mx.array, first: List[int], pads: List[int], T: int) -> tuple:
        """A token's step: the columns of the keys each row's query attends to, (B, 4 x 512 + 4), and which of them
        are real (the others name the query's own column)."""
        B, r, take = iq.shape[0], self.ratio, self.budget // self.ratio
        fin = [(f + 1) // r for f in first]
        scores = self._scores(iq, self._groups(gvals, slice(None), pads, max(max(fin), take)), mx.array(fin)[:, None])[:, 0]
        gid = mx.argpartition(-scores, kth=take - 1, axis=-1)[:, :take].astype(mx.int32)
        ok = mx.take_along_axis(scores, gid, axis=-1) > -mx.inf
        pad = mx.array(pads, dtype=mx.int32)[:, None]
        own = pad + mx.array(first, dtype=mx.int32)[:, None]
        groups = (pad[..., None] + gid[..., None] * r + mx.arange(r, dtype=mx.int32)).reshape(B, take * r)
        tail = pad + mx.array(fin, dtype=mx.int32)[:, None] * r + mx.arange(r, dtype=mx.int32)
        valid = mx.concatenate([mx.repeat(ok, r, axis=1), tail <= own], axis=1)
        return mx.where(valid, mx.concatenate([groups, tail], axis=1), own), valid

    def _project(self, x: mx.array) -> tuple:
        """(each head's query and gate, the keys, the values) of ``x``."""
        return self.q_proj(x), self.k_proj(x), self.v_proj(x)

    def __call__(self, x: mx.array, cache: Optional[Any] = None, state: Optional[Any] = None) -> mx.array:
        B, L, _ = x.shape
        first, pads = rows_at(cache, B), pads_of(cache, B)
        qg, k, v = self._project(x)
        q, gate = mx.split(qg.reshape(B, L, self.num_attention_heads, -1), 2, axis=-1)
        gate = gate.reshape(B, L, -1)
        pos = mx.array(first)[:, None] + mx.arange(L)
        queries = rotate(self.q_norm(q).transpose(0, 2, 1, 3), pos[:, None], self.rope_dims, self.theta)
        keys = rotate(self.k_norm(k.reshape(B, L, self.num_key_value_heads, -1)).transpose(0, 2, 1, 3),
                      pos[:, None], self.rope_dims, self.theta)
        values = v.reshape(B, L, self.num_key_value_heads, -1).transpose(0, 2, 1, 3)
        if cache is not None:
            keys, values = cache.update_and_fetch(keys, values)
        ix = self.indexer
        qk = ix.index_qk_proj(x)
        gvals = self._store(qk[..., ix.heads * ix.dims:], state, first)
        out = self._attend(queries, keys, values, qk, pos, gvals, first, pads, (cache, state))
        return self.o_proj((out.astype(mx.float32) * mx.sigmoid(gate.astype(mx.float32))).astype(out.dtype))

    def _attend(self, queries, keys, values, qk, pos, gvals, first: List[int], pads: List[int], caches=None) -> mx.array:
        """Each query's attention over the keys its indexer leaves it, (B, L, heads * head_dim), before the gate.
        (``caches``: the layer's two caches, for qwen4_fast's kernels, which read their buffers.)"""
        B, L, T = queries.shape[0], queries.shape[2], keys.shape[2]
        r, take = self.ratio, self.budget // self.ratio
        if all((f + L) // r <= take for f in first):
            mask = self._plain(first, pads, L, T)
        elif L == 1:
            idx, valid = self._selected(self._index_queries(qk, pos), gvals, first, pads, T)
            keys = mx.take_along_axis(keys, idx[:, None, :, None], axis=2)
            values = mx.take_along_axis(values, idx[:, None, :, None], axis=2)
            mask = valid[:, None, None, :]
        else:
            mask = self._masks(self._index_queries(qk, pos), gvals, first, pads, L, T)
        out = mx.fast.scaled_dot_product_attention(queries, keys, values, scale=self.scale, mask=mask)
        return out.transpose(0, 2, 1, 3).reshape(B, L, -1)


def e4m3_values() -> np.ndarray:
    """The float32 each byte of an 8-bit float stands for (FP8 E4M3: a sign, 4 bits of exponent biased by 7, 3 of
    mantissa; no infinities, 0x7f and 0xff are not numbers), as Qwen3.8-Flash-Next's release stores its experts and
    its n-gram table."""
    b = np.arange(256)
    e, m = (b >> 3) & 15, (b & 7).astype(np.float64)
    v = np.where(e == 0, m * 2.0 ** -9, (1 + m / 8) * 2.0 ** (e - 7.0))
    v[(e == 15) & (m == 7)] = np.nan
    return np.where(b >> 7 == 1, -v, v).astype(np.float32)


class NgramTable:
    """The build's n-gram rows on the disk: ``rows(ids)`` gives float32 rows for int ids of any shape.

    A token's 16 rows are 16 places of a 20 GB file, and a row not read before is a read of the disk: through a
    mapping, one page fault after another (16 rows: 4 ms on an M4 Pro's disk, a fifth of a token's step; a prompt's
    4,096: 0.7 s). Here the rows not seen lately are read by ``WORKERS`` threads at once (16 rows: 0.5 ms; 4,096: 60
    ms), and the last ``KEEP`` rows read are kept (a text's n-grams repeat)."""

    WORKERS, KEEP = 16, 1 << 16

    def __init__(self, folder, spec: dict):
        folder = Path(folder)
        self.dim = int(spec["dim"])
        self.fd = os.open(folder / spec["file"], os.O_RDONLY)
        # (Qwen3.8-Flash-Next's build, convert_qwen38.py: the release's own 8-bit floats, one scale for the table)
        self.codes = e4m3_values() * np.float32(spec["scale"]) if spec.get("format") == "e4m3" else None
        self.scales_fd = None if self.codes is not None else os.open(folder / spec["scales"], os.O_RDONLY)
        self.seen: dict = {}
        self.pool: Optional[Any] = None
        self._warm(folder / spec["file"])

    def _warm(self, path) -> None:
        """Where the Mac's memory is at least four times the table (a 51 GB table on a 512 GB Mac; never the 24 GB
        Mac the first build was made for), a thread reads the file through once, so its rows are in the system's
        file cache before a text asks for them. LOCALS_QWEN4_NGRAM_WARM=0 or 1 says so either way."""
        size = os.path.getsize(path)
        want = os.environ.get("LOCALS_QWEN4_NGRAM_WARM")
        if want == "0" or (want != "1" and 4 * size > os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")):
            return

        def read() -> None:
            fd, buf, at = os.open(path, os.O_RDONLY), bytearray(64 << 20), 0
            try:
                while (got := os.preadv(fd, [buf], at)) > 0:
                    at += got
            finally:
                os.close(fd)

        import threading

        threading.Thread(target=read, daemon=True, name="ngram-warm").start()

    def _read(self, ids: np.ndarray) -> np.ndarray:
        """Rows ``ids`` (n,) of the file, (n, dim) float32: each an int8 row times its float16 scale (or, with
        ``codes``, each byte the float it stands for)."""
        n, D, w = ids.size, self.dim, min(self.WORKERS, ids.size)
        if self.codes is not None:
            raw, where = np.empty((n, D), np.uint8), ids.tolist()

            def take(lo: int) -> None:
                for i in range(lo, n, w):
                    if os.preadv(self.fd, [raw[i]], where[i] * D) != D:
                        raise OSError("the n-gram table ends before row %d" % where[i])

            self._run_readers(n, take)
            return self.codes[raw]
        rows, scales, where = np.empty((n, D), np.int8), np.empty((n,), np.float16), ids.tolist()

        def read(lo: int) -> None:
            for i in range(lo, n, w):
                if os.preadv(self.fd, [rows[i]], where[i] * D) != D or os.preadv(self.scales_fd, [scales[i : i + 1]], where[i] * 2) != 2:
                    raise OSError("the n-gram table ends before row %d" % where[i])

        self._run_readers(n, read)
        return rows.astype(np.float32) * scales.astype(np.float32)[:, None]

    def _run_readers(self, n: int, read) -> None:
        w = min(self.WORKERS, n)
        if w <= 1:
            read(0)
        else:
            if self.pool is None:
                from concurrent.futures import ThreadPoolExecutor

                self.pool = ThreadPoolExecutor(self.WORKERS, thread_name_prefix="ngram")
            list(self.pool.map(read, range(w)))

    def close(self) -> None:
        if getattr(self, "pool", None) is not None:
            self.pool.shutdown(wait=False)
            self.pool = None
        for attr in ("fd", "scales_fd"):
            fd = getattr(self, attr, -1)
            if isinstance(fd, int) and fd >= 0:
                with contextlib.suppress(OSError):
                    os.close(fd)
                setattr(self, attr, -1)
        for fd in getattr(self, "_fds", ()):
            with contextlib.suppress(OSError):
                os.close(fd)
        if hasattr(self, "_fds"):
            self._fds.clear()

    def __del__(self):
        self.close()

    def rows(self, ids: np.ndarray) -> np.ndarray:
        keep = self.KEEP
        buf = getattr(self, "_cache_buf", None)
        if buf is None or buf.shape[0] != keep:
            buf = self._cache_buf = np.empty((keep, self.dim), np.float32)
            self.seen.clear()
            self._ring_keys = [None] * keep
            self._ring_idx = 0
        smap = self.seen
        flat = ids.reshape(-1)
        if flat.size <= 64:
            slots = [smap.get(k, -1) for k in flat.tolist()]
            if -1 not in slots:
                return buf[slots].reshape(*ids.shape, self.dim)
        uniq, inv = np.unique(flat, return_inverse=True)
        out, keys, miss = np.empty((uniq.size, self.dim), np.float32), uniq.tolist(), []
        for i, r in enumerate(keys):
            s = smap.get(r, -1)
            if s < 0:
                miss.append(i)
            else:
                out[i] = buf[s]
        if miss:
            got = self._read(uniq[miss])
            out[miss] = got
            rkeys, ridx = self._ring_keys, self._ring_idx
            for j in range(max(0, len(miss) - keep), len(miss)):
                k = keys[miss[j]]
                old_k = rkeys[ridx]
                if old_k is not None:
                    smap.pop(old_k, None)
                buf[ridx] = got[j]
                smap[k] = ridx
                rkeys[ridx] = k
                ridx = (ridx + 1) % keep
            self._ring_idx = ridx
        return out[inv].reshape(*ids.shape, -1)

class SafetensorsNgramTable(NgramTable):
    """N-gram rows read directly from quantized safetensors shards on disk (e.g. MLX oQ4e checkpoints)."""

    def __init__(self, folder, quant: Optional[dict] = None, weight_scale: float = 1.0):
        folder = Path(folder)
        index_path = folder / "model.safetensors.index.json"
        weight_map = json.loads(index_path.read_text())["weight_map"]
        found = sorted(
            (int(k.split(".ngram_embedding.shards.", 1)[1].split(".", 1)[0]), k.split(".ngram_embedding.shards.", 1)[0] + ".ngram_embedding.shards.")
            for k in weight_map if ".ngram_embedding.shards." in k and k.endswith(".weight")
        )
        if not found or [i for i, _ in found] != list(range(len(found))):
            raise FileNotFoundError(f"missing or non-contiguous ngram_embedding shards in {index_path}")
        shard_prefix = found[0][1]

        headers: Dict[str, tuple[int, int, dict]] = {}
        self._fds: List[int] = []
        self._shards: List[tuple[int, int, int, int]] = []
        self.weight_scale, self.seen, self.pool = float(weight_scale), {}, None
        quant = quant or {}
        base_q = {k: v for k, v in quant.items() if k in ("group_size", "bits", "mode")}

        def meta(key: str):
            fname = weight_map[key]
            if fname not in headers:
                fd = os.open(folder / fname, os.O_RDONLY)
                hlen = struct.unpack("<Q", os.pread(fd, 8, 0))[0]
                headers[fname] = (fd, 8 + hlen, json.loads(os.pread(fd, hlen, 8)))
                self._fds.append(fd)
            fd, base, hdr = headers[fname]
            return fd, base, hdr[key]

        spec0 = None
        for sid, _ in found:
            (w_fd, wb, wm), (s_fd, sb, sm), (b_fd, bb, bm) = (meta(f"{shard_prefix}{sid}.{t}") for t in ("weight", "scales", "biases"))
            qspec = quant.get(f"{shard_prefix}{sid}", base_q)
            bits, gs = int(qspec.get("bits", 4)), int(qspec.get("group_size", 32))
            rows, w_cols = wm["shape"]
            n_groups = sm["shape"][1]
            dim = w_cols * (32 // bits)
            cur = (dim, rows, bits, gs, sm["dtype"])
            if (not (w_fd == s_fd == b_fd) or wm["dtype"] != "U32" or sm["shape"] != [rows, n_groups] or bm["shape"] != [rows, n_groups]
                    or bits not in (4, 8) or qspec.get("mode", "affine") != "affine" or dim != n_groups * gs or sm["dtype"] not in ("BF16", "F16")):
                raise ValueError(f"invalid ngram shard {sid}: {wm}, {sm}, {qspec}")
            if spec0 is None:
                spec0 = cur
                self.dim, self.shard_rows, self.bits, self.group_size = dim, rows, bits, gs
                self._w_cols, self._n_groups, self._scale_dtype = w_cols, n_groups, sm["dtype"]
                self._w_stride, self._s_stride = w_cols * 4, n_groups * 2
                self._shifts = np.arange(0, 32, bits, dtype=np.uint32)
                self._mask = np.uint32((1 << bits) - 1)
            elif cur != spec0:
                raise ValueError(f"inconsistent ngram shard {sid}: {cur} != {spec0}")
            self._shards.append((w_fd, wb + wm["data_offsets"][0], sb + sm["data_offsets"][0], bb + bm["data_offsets"][0]))

    def _read(self, ids: np.ndarray) -> np.ndarray:
        n = ids.size
        w_buf = np.empty((n, self._w_cols), np.uint32)
        s_buf = np.empty((n, self._n_groups), np.uint16)
        b_buf = np.empty((n, self._n_groups), np.uint16)
        w_stride, s_stride, shard_rows, shards = self._w_stride, self._s_stride, self.shard_rows, self._shards
        where = ids.tolist()
        w_run = min(self.WORKERS, n)

        def read(lo: int) -> None:
            for i in range(lo, n, w_run):
                sid, row = divmod(where[i], shard_rows)
                fd, wo, so, bo = shards[sid]
                if (os.preadv(fd, [w_buf[i]], wo + row * w_stride) != w_stride
                        or os.preadv(fd, [s_buf[i]], so + row * s_stride) != s_stride
                        or os.preadv(fd, [b_buf[i]], bo + row * s_stride) != s_stride):
                    raise OSError("the n-gram shard ends before row %d" % where[i])

        self._run_readers(n, read)
        qvals = ((w_buf[:, :, None] >> self._shifts) & self._mask).reshape(n, self._n_groups, self.group_size).astype(np.float32)
        match self._scale_dtype:
            case "BF16":
                sc = (s_buf.astype(np.uint32) << 16).view(np.float32)[:, :, None]
                bi = (b_buf.astype(np.uint32) << 16).view(np.float32)[:, :, None]
            case _:
                sc = s_buf.view(np.float16).astype(np.float32)[:, :, None]
                bi = b_buf.view(np.float16).astype(np.float32)[:, :, None]
        out = (qvals * sc + bi).reshape(n, self.dim)
        if self.weight_scale != 1.0:
            out *= self.weight_scale
        return out


class PLE(nn.Module):
    """The n-gram layer: hashed bigram and trigram rows, gated by the streams, with a short dilated convolution.

    ``state`` (an ArraysCache of two): the convolution's last 9 inputs (B, 9, 4 x hidden) and the last two tokens
    (B, 2). A pass of a few tokens made with ``want_states`` leaves what takes it back the way a gated delta layer
    does (``token_states``, ``token_conv``), so the engine's rewind is the same for both."""

    def __init__(self, args: TextArgs):
        super().__init__()
        self.n, self.dims, self.eps = args.hc_count, args.hidden_size, args.rms_norm_eps
        wide = self.n * self.dims
        self.key_proj = nn.Linear(args.ple_embed_dim, wide, bias=False)
        self.value_proj = nn.Linear(args.ple_embed_dim, self.dims, bias=False)
        self.norm_key, self.norm_query, self.norm_conv = (Norm(wide, self.dims, self.eps) for _ in range(3))
        self.kernel, self.dilation = args.ple_conv_kernel_size, args.ngram_size
        self.conv1d = nn.Conv1d(wide, wide, self.kernel, groups=wide, bias=False)  # weight (C, K, 1)
        self.context, self.per, self.eos = args.ngram_size - 1, args.heads_per_ngram, int(args.eos_token_id)
        self.table = self.consts = None  # (set by Model: the mapped table and the hashing's numbers)

    def ids(self, tokens: np.ndarray, before: Optional[np.ndarray]) -> np.ndarray:
        """Table rows for each token of ``tokens`` (B, L) int64 after the ``before`` (B, 2) tokens: (B, L, 16)."""
        mult, offsets, sizes = self.consts
        B, L = tokens.shape
        if L == 1 and self.context == 2:
            t0 = tokens[:, 0]
            if before is None:
                b0 = b1 = np.full((B,), self.eos, dtype=np.int64)
            else:
                b0, b1 = before[:, 0], before[:, 1]
            s2 = np.where(b1 == self.eos, self.eos, b0)
            with np.errstate(over="ignore"):
                m2 = np.bitwise_xor(t0 * mult[0], b1 * mult[1])
                m3 = np.bitwise_xor(m2, s2 * mult[2])
            out = np.empty((B, 1, 2 * self.per), dtype=np.int64)
            out[:, 0, : self.per] = np.remainder(m2[:, None], sizes[: self.per]) + offsets[: self.per]
            out[:, 0, self.per :] = np.remainder(m3[:, None], sizes[self.per :]) + offsets[self.per :]
            return out
        hist = np.concatenate([np.full((B, self.context), self.eos, np.int64) if before is None else before, tokens], axis=1)
        n = hist.shape[1]
        at = np.arange(n)
        last_eos = np.maximum.accumulate(np.where(hist == self.eos, at[None, :], -1), axis=1)
        seg = np.concatenate([np.full((B, 1), -1), last_eos[:, :-1]], axis=1) + 1  # where each token's text starts
        shifted = [hist]
        for s in range(1, self.context + 1):
            src = np.take_along_axis(hist, np.broadcast_to(np.maximum(at - s, 0), (B, n)), axis=1)
            shifted.append(np.where((at[None, :] - seg >= s) & (at[None, :] - s >= 0), src, self.eos))
        blocks = []
        with np.errstate(over="ignore"):
            for ngram in range(2, self.context + 2):
                mixed = shifted[0] * mult[0]
                for p in range(1, ngram):
                    mixed = np.bitwise_xor(mixed, shifted[p] * mult[p])
                h = slice((ngram - 2) * self.per, (ngram - 1) * self.per)
                blocks.append(np.remainder(mixed[..., None], sizes[h]) + offsets[h])
        return np.concatenate(blocks, axis=-1)[:, -L:]

    def _last(self, before: Optional[np.ndarray], toks: np.ndarray) -> np.ndarray:
        """The last two tokens of texts whose states had ``before`` and that ``toks`` continue."""
        hist = toks if before is None else np.concatenate([before, toks], axis=1)
        if hist.shape[1] < self.context:
            hist = np.concatenate([np.full((hist.shape[0], self.context - hist.shape[1]), self.eos, np.int64), hist], axis=1)
        return hist[:, -self.context:]

    # The gate is a dozen float32 arrays of a token's four streams each: for a 1,024-token pass 0.66 GB at once,
    # the largest of the pass. A token's gate reads that token alone, so a long pass makes it SLICE tokens at a time
    # from the two projections of the whole pass (a product of fewer rows rounds differently: those stay whole).
    SLICE = 128

    def _gated(self, keys: mx.array, values: mx.array, streams: mx.array) -> mx.array:
        """The table's ``values`` for each token, gated by how its rows' ``keys`` agree with the streams: (B, L, 4 x
        hidden)."""
        B, L, wide = streams.shape
        shape = (B, L, self.n, self.dims)
        key = self.norm_key(keys).reshape(shape).astype(mx.float32)
        query = self.norm_query(streams).reshape(shape).astype(mx.float32)
        gate = (key * query).sum(axis=-1, keepdims=True) / (self.dims ** 0.5)
        gate = mx.sqrt(mx.maximum(mx.abs(gate), 1e-6)) * mx.sign(gate)
        return (mx.sigmoid(gate) * values.astype(mx.float32)[..., None, :]).reshape(B, L, wide).astype(streams.dtype)

    def _lookup_embed(self, tokens: mx.array, state: Optional[Any], B: int, L: int, dtype):
        toks = np.asarray(tokens, dtype=np.int64)
        before = None
        if state is not None and state[1] is not None:
            hc = getattr(state, "_host_last", None)
            before = hc[1] if (hc is not None and hc[0] is state[1]) else np.asarray(state[1], dtype=np.int64)
        emb = mx.array(self.table.rows(self.ids(toks, before)).reshape(B, L, -1)).astype(dtype)
        # (rows read together and padded on the right: each row's state is the one at its own end)
        lengths = getattr(state, "lengths", None)
        ends = None if lengths is None else [min(max(int(n), 0), L) for n in lengths.tolist()]
        if state is not None:
            if ends is None:
                last = self._last(before, toks)
            else:
                last = np.concatenate([self._last(None if before is None else before[b: b + 1], toks[b: b + 1, :n])
                                       if n or before is None else before[b: b + 1] for b, n in enumerate(ends)])
            last_mx = mx.array(last.astype(np.float32))
            state[1] = last_mx
            state._host_last = (last_mx, last)
            if getattr(state, "want_states", False) and L > 1:
                state.token_states = mx.array(np.stack([self._last(before, toks[:, : i + 1]) for i in range(L)]).astype(np.float32))
        return emb, ends

    def _project_kv(self, emb: mx.array):
        return self.key_proj(emb), self.value_proj(emb)

    def __call__(self, streams: mx.array, tokens: mx.array, state: Optional[Any] = None) -> mx.array:
        B, L, wide = streams.shape
        emb, ends = self._lookup_embed(tokens, state, B, L, streams.dtype)
        keys, values = self._project_kv(emb)
        if L >= 2 * self.SLICE:  # (a prompt)
            parts = []
            for s in range(0, L, self.SLICE):
                e = s + self.SLICE
                parts.append(self._gated(keys[:, s:e], values[:, s:e], streams[:, s:e]))
                mx.eval(parts[-1])
            gated = mx.concatenate(parts, axis=1)
        else:
            gated = self._gated(keys, values, streams)
        normed = self.norm_conv(gated)
        keep = (self.kernel - 1) * self.dilation
        prev = state[0] if state is not None and state[0] is not None else mx.zeros((B, keep, wide), dtype=normed.dtype)
        window = mx.concatenate([prev, normed], axis=1)
        if state is not None:
            if ends is None:
                state[0] = mx.contiguous(window[:, -keep:])
            else:
                state[0] = mx.take_along_axis(window, (mx.array(ends)[:, None] + mx.arange(keep))[..., None], axis=1)
            if getattr(state, "want_states", False) and L > 1:
                state.token_conv = (prev, normed)
            state.advance(L)
        w = self.conv1d.weight[:, :, 0].astype(mx.float32)  # (C, K): tap j reads the input 3 (K - 1 - j) tokens back
        conv = sum(window[:, j * self.dilation: j * self.dilation + L].astype(mx.float32) * w[:, j] for j in range(self.kernel))
        return (gated.astype(mx.float32) + nn.silu(conv)).astype(streams.dtype)


class DecoderLayer(nn.Module):
    def __init__(self, args: TextArgs, index: int):
        super().__init__()
        self.is_linear = args.layer_types[index] == "linear_attention"
        if self.is_linear:
            self.linear_attn = GatedDeltaNet(args)
        else:
            self.self_attn = Attention(args)
        self.mlp = Qwen3NextSparseMoeBlock(args)
        if index + 1 in args.ple_layer_ids:
            self.ple = PLE(args)
        self.attn_hyper_connection = GatedResidual(args)
        self.mlp_hyper_connection = GatedResidual(args)

    def __call__(self, streams: mx.array, tokens: mx.array, cache=None, extra=None) -> mx.array:
        """``cache``: the layer's own (a gated delta layer's two arrays, or attention's keys and values); ``extra``:
        the indexer's state, or the n-gram layer's."""
        if "ple" in self:
            streams = (streams.astype(mx.float32) + self.ple(streams, tokens, extra).astype(mx.float32)).astype(streams.dtype)
        x, weights = self.attn_hyper_connection(streams)
        return self.feed(self.attn_hyper_connection.put(streams, self.mixed(x, cache, extra), weights))

    def mixed(self, x: mx.array, cache=None, extra=None) -> mx.array:
        """The layer's gated delta layer or attention on ``x`` (B, L, hidden)."""
        if not self.is_linear:
            return self.self_attn(x, cache, extra)
        # (rows read together, of different lengths: the layer's own mask of what is padding, as Qwen3.5's)
        padded = cache is not None and (cache.lengths is not None or cache.left_padding is not None)
        return self.linear_attn(x, cache.make_mask(x.shape[1]) if padded else None, cache)

    def feed(self, streams: mx.array) -> mx.array:
        """The streams after the layer's experts."""
        x, weights = self.mlp_hyper_connection(streams)
        return self.mlp_hyper_connection.put(streams, self.mlp(x), weights)


class Body(nn.Module):
    # Whether each layer's streams go to the GPU as soon as the layer is built (qwen4_fast.fuse sets it). A token's
    # step is about 900 kernels, and building them takes Python 4.5 ms of an M4 Pro during which the GPU, handed the
    # whole step at its end, did nothing: 17.4 ms a token so, 12.9 with a layer handed over at a time.
    hand_over = False

    def __init__(self, args: TextArgs):
        super().__init__()
        self.args = args
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [DecoderLayer(args, i) for i in range(args.num_hidden_layers)]
        self.hyper_connection_mixer = GatedResidual(args, combine=False)

    def extras(self) -> List[bool]:
        """(per layer) whether it has a second cache entry: attention's indexer, the n-gram layer."""
        return [not l.is_linear or "ple" in l for l in self.layers]

    def __call__(self, inputs: mx.array, cache: Optional[List[Any]] = None) -> mx.array:
        return self.hyper_connection_mixer(self.streams(inputs, cache))

    def streams(self, inputs: mx.array, cache: Optional[List[Any]] = None) -> mx.array:
        """The four streams after the last layer (B, L, 4 x hidden): what the mixer reads, and the drafting head."""
        h = self.embed_tokens(inputs)
        streams = mx.concatenate([h] * self.args.hc_count, axis=-1)
        at = 0
        every = int(self.hand_over)  # (True: every layer; n: every n-th, qwen4_fast.calibrate's choice on another GPU)
        for i, (layer, two) in enumerate(zip(self.layers, self.extras())):
            own = cache[at] if cache is not None else None
            extra = cache[at + 1] if cache is not None and two else None
            at += 2 if two else 1
            streams = layer(streams, inputs, own, extra)
            if every and (i + 1) % every == 0:
                mx.async_eval(streams)
        draft = getattr(self, "draft", None)  # (the drafting head, once it is the model's: Draft.bind)
        if draft is not None and cache is not None and len(cache) >= at + draft.cache_entries:
            draft.absorb(streams, h, cache[at: at + draft.cache_entries])
        return streams


class Draft(nn.Module):
    """The release's drafting head (``mtp.``): one attention layer of its own that reads the model's streams at a
    position and the token after it, and whose mixed output, through the model's own head, is the token after that.

    A draft further ahead is the same layer again, on its own streams and the token it just drafted, a position on.
    Its attention has a key for every position of the text (so it reads a prompt as the model does, a token behind),
    and those a draft wrote are written again from the model's streams once the model has read the tokens. As vLLM
    and SGLang compute it (transformers leaves the head out)."""

    def __init__(self, args: TextArgs):
        super().__init__()
        from dataclasses import replace

        self.n, self.dims = args.hc_count, args.hidden_size
        wide = self.n * self.dims
        self.pre_fc_norm_hidden = Norm(wide, eps=args.rms_norm_eps)  # (one norm over the four streams together)
        self.pre_fc_norm_embedding = Norm(self.dims, eps=args.rms_norm_eps)
        self.fc_hidden = nn.Linear(self.dims, self.dims, bias=False)
        self.fc_embedding = nn.Linear(self.dims, self.dims, bias=False)
        self.layers = [DecoderLayer(replace(args, layer_types=["full_attention"], ple_layer_ids=[], num_hidden_layers=1), 0)]
        self.hyper_connection_mixer = GatedResidual(args, combine=False)

    # What ``make_cache`` adds to the model's cache for the head's one layer: its attention's keys and values, its
    # indexer's, and the model's streams at the last position read (the engine counts a draft model's entries).
    cache_entries = 3
    depth = 2  # drafts a round: a third is kept too seldom to pay for its row of the model's pass
    min_p = 0.0  # a round stops at the draft the head gives no more than this (the model's ``draft_min_p``)

    def make_cache(self) -> List[Any]:
        return [KVCache(), KVCache(), ArraysCache(size=2)]

    def bind(self, target) -> "Draft":
        """Make the head ``target``'s (a TextModel): the model's passes then keep the head's caches (``absorb``), its
        ``make_cache`` has them last, and the engine asks the head for drafts as it asks Inkling 2's (``draft``)."""
        object.__setattr__(self, "_target", target)  # (not one of the head's modules: the model has the head)
        object.__setattr__(self, "_fold", True)  # (what the engine takes for a draft model ready to draft)
        object.__setattr__(target.model, "draft", self)
        target.mtp = self
        return self

    def __call__(self, streams: mx.array, embeds: mx.array, cache: Optional[List[Any]] = None) -> mx.array:
        """The head's streams (B, L, 4 x hidden) for the model's (or its own) ``streams`` at L positions and the
        embeddings (B, L, hidden) of the tokens after them. ``mixed`` of them goes to the model's head."""
        B, L, wide = streams.shape
        token = self.fc_embedding(self.pre_fc_norm_embedding(embeds))
        each = self.fc_hidden(self.pre_fc_norm_hidden(streams).reshape(B, L, self.n, self.dims))
        x = (each + token[..., None, :]).reshape(B, L, wide)
        own, extra = cache[:2] if cache is not None else (None, None)
        return self.layers[0](x, None, own, extra)

    def mixed(self, streams: mx.array) -> mx.array:
        return self.hyper_connection_mixer(streams)

    def absorb(self, streams: mx.array, embeds: mx.array, cache: List[Any]) -> None:
        """What a pass of the model left, into the head's caches: the model's ``streams`` (B, L, 4 x hidden) after its
        last layer and the embeddings (B, L, hidden) of the tokens it read. The head's layer reads each position's
        streams with the token after it, so a pass writes the keys of the position before it and of all its own
        but the last, whose streams are kept for the next pass (``cache[2]``: as float32, with a second array the
        engine's merges need; a pass made with ``want_states`` leaves what takes it back, as a gated delta layer).
        Rows read together and padded on the right keep the streams at their own ends; a row that starts a text
        beside rows that continue one gets a key from no streams before its first (seldom: prompts read together,
        some from the prompt cache)."""
        own, extra, state = cache
        B, L, wide = streams.shape
        before = state[1]
        if before is not None:
            src, after = mx.concatenate([before[:, None].astype(streams.dtype), streams[:, :-1]], axis=1), embeds
        else:
            src, after = streams[:, :-1], embeds[:, 1:]
        if src.shape[1]:
            self(src, after, [own, extra])
        lengths = getattr(state, "lengths", None)
        if lengths is None:
            last = streams[:, -1].astype(mx.float32)
        else:
            ends = mx.clip(lengths, 0, L)
            last = streams[mx.arange(B), mx.maximum(ends - 1, 0)].astype(mx.float32)
            last = mx.where((ends > 0)[:, None], last, mx.zeros_like(last) if before is None else before)
        state[0], state[1] = mx.zeros((B, 1, 1), dtype=mx.float32), last
        if getattr(state, "want_states", False) and L > 1:
            state.token_states = mx.swapaxes(streams, 0, 1).astype(mx.float32)
            state.token_conv = (state[0], mx.zeros((B, L, 1), dtype=mx.float32))
        state.advance(L)
        # (nothing else reads these before the next pass or a draft: unevaluated, a text's passes would be one graph)
        mx.async_eval([a for a in (own.keys, own.values, extra.keys, extra.values, last) if a is not None])

    def draft(
        self,
        anchor: int,
        cache: List[Any],
        count: Optional[int] = None,
        *,
        min_p1: Optional[float] = None,
        min_cum: Optional[float] = None,
        return_lists: bool = False,
        unroll: bool = False,
    ):
        """Up to ``count`` tokens after ``anchor`` (the token the model reads next), greedy, and the head's
        probability of each; None where the caches hold no pass to draft from. One text. A draft further ahead is
        the head's layer again on its own streams and the token it just drafted; the keys those steps write are
        left behind the caches' ends, where the model's next pass writes its own (``absorb``). A probability is that
        of the drafts so far together (the model keeps a draft only with those before it); the draft that takes it
        to ``min_p`` or less ends the round (it is returned: the caller sees why)."""
        own, extra, state = cache
        pending = state[1]
        if pending is None or pending.shape[0] != 1:
            return None
        target = self._target
        body, count = target.model, self.depth if count is None else count
        if count <= 0:
            return ([], []) if return_lists else (mx.zeros((0,), dtype=mx.int32), mx.zeros((0,), dtype=mx.float32))
        from ..qwen4_fast import logits_top1_prob

        thr0 = self.min_p if min_p1 is None else min_p1
        thr_cum = thr0 if min_cum is None else min_cum
        marks = [(c.offset, getattr(c, "_idx", None)) for c in (own, extra)]
        tok, toks, probs, sure = mx.array([[anchor]], dtype=mx.int32), [], [], 1.0
        embed = body.embed_tokens(tok)
        h = pending[:, None].astype(embed.dtype)
        own_phys = int(own._idx) if hasattr(own, "_idx") else int(own.offset)
        budget = self.layers[0].self_attn.budget
        extra._scratch = True
        try:
            if (unroll or (thr0 <= 0.0 and thr_cum <= 0.0)) and count == 2 and own_phys + 2 <= budget:
                h0 = self(h, embed, [own, extra])
                tok0, p0 = logits_top1_prob(target.lm_head(self.mixed(h0)[:, -1:])[:, -1])
                mx.async_eval(tok0, p0)
                emb1 = body.embed_tokens(tok0)
                h1 = self(h0, emb1, [own, extra])
                tok1, p1 = logits_top1_prob(target.lm_head(self.mixed(h1)[:, -1:])[:, -1])
                mx.eval(tok0, p0, tok1, p1)
                t0v, p0v = tok0.item(), p0.item()
                if thr0 > 0.0 and p0v <= thr0:
                    toks, probs = [t0v], [p0v]
                else:
                    toks, probs = [t0v, tok1.item()], [p0v, p0v * p1.item()]
            else:
                for step_i in range(count):
                    h = self(h, embed, [own, extra])
                    raw_logits = target.lm_head(self.mixed(h)[:, -1:])[:, -1]
                    tok, p = logits_top1_prob(raw_logits)
                    has_more = step_i + 1 < count
                    next_embed = body.embed_tokens(tok) if has_more else None
                    ev = [tok, p]
                    if next_embed is not None:
                        ev.append(next_embed)
                    if extra.keys is not None:
                        ev.extend((extra.keys, extra.values))
                    mx.eval(*ev)
                    sure *= p.item()
                    toks.append(tok.item())
                    probs.append(sure)
                    if sure <= (thr0 if step_i == 0 else thr_cum):
                        break
                    embed = next_embed
        finally:
            extra._scratch = False
            for c, (offset, idx) in zip((own, extra), marks):
                c.offset = offset
                if idx is not None:
                    c._idx = idx
        if return_lists:
            return toks, probs
        return mx.array(toks, dtype=mx.int32), mx.array(probs, dtype=mx.float32)


def load_draft(model, folder) -> Optional[Draft]:
    """The build's drafting head (``model-mtp-*.safetensors`` or ``mtp.*`` shards via ``model.safetensors.index.json``,
    quantized as ``mtp_quantization`` or ``quantization`` says), or None if the build has none."""
    folder = Path(folder)
    files = sorted(folder.glob("model-mtp-*.safetensors"))
    if not files:
        index_path = folder / "model.safetensors.index.json"
        if not index_path.exists():
            return None
        wmap = json.loads(index_path.read_text()).get("weight_map") or {}
        files = [folder / name for name in sorted({fn for k, fn in wmap.items() if k.startswith("mtp.")})]
        if not files:
            return None
    config = json.loads((folder / "config.json").read_text())
    text = model.language_model if hasattr(model, "language_model") else model
    draft = Draft(text.args)
    weights = {}
    for f in files:
        for k, v in mx.load(str(f)).items():
            if not k.startswith("mtp.") or k == "mtp.hyper_connection_mixer.block_inject_weight.weight":
                continue  # (the mixer adds nothing back: the release's weight for it is not used)
            if k.endswith(ZERO_CENTRED + (".pre_fc_norm_hidden.weight", ".pre_fc_norm_embedding.weight")):
                v = (v.astype(mx.float32) + 1.0).astype(v.dtype)
            weights[k[len("mtp."):]] = v
    qcfg = config.get("quantization") or {}
    base = {k: v for k, v in qcfg.items() if k in ("group_size", "bits", "mode")}
    how = {k[len("mtp."):]: v for k, v in qcfg.items() if isinstance(v, dict) and k.startswith("mtp.")}
    how.update({k[len("mtp."):]: v for k, v in (config.get("mtp_quantization") or {}).items()})

    def pick(path, module):
        if not hasattr(module, "to_quantized") or f"{path}.scales" not in weights:
            return False
        return how.get(path, base)

    nn.quantize(draft, class_predicate=pick)
    draft.load_weights(list(weights.items()), strict=True)
    draft.eval()
    return draft


class TextModel(nn.Module):
    prefill_chunk_tokens = 1024  # a prompt's pass: 690 tokens a second on an M4 Pro, 645 at 512, with 17.5 GB at its peak
    # The server's prompt cache where the weights leave it no room of its own (16 GB of a 24 GB Mac's 20.5): a
    # 40,000-token conversation's keys and values, where the default would be 1.5 GB.
    prompt_cache_bytes = 1 << 30
    # A pass over a prompt holds memory by its size (qwen4_fast.READ_ROWS), and the engine reads this model's prompts
    # in passes of ``prefill_chunk_tokens`` at most: the room it keeps for a read is then that of a pass of the
    # tokens left to read, not of 2,048 (1.5 GB where none that long was ever recorded: a 23,000-token document's
    # state was handed to the first follow-up question with no copy kept, and the second read it all again, 46 s).
    read_room_by_size = True
    # A prefix of 256 tokens or more is kept for the next request (the server's default is 1,024, a second and a
    # half of reading here: a 930-token document was read again for every question about it).
    checkpoint_tokens = 256

    def __init__(self, args: TextArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        # What a token adds to a text's state, for the engine's memory guard: keys and values of two heads in each
        # attention layer and the indexer's of one, in 16 bits (25.6 KB with the release's sizes; counted from the
        # caches' number and the widest projection it was 41 KB).
        full = sum(t != "linear_attention" for t in args.layer_types)
        self.kv_bytes_per_token = full * 4 * (args.num_key_value_heads * args.head_dim + args.indexer_kv_heads * args.indexer_head_dim)
        self.model = Body(args)
        self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)

    def __call__(self, inputs: mx.array, cache: Optional[List[Any]] = None) -> mx.array:
        return self.lm_head(self.model(inputs, cache))

    @property
    def layers(self):
        return self.model.layers

    def want_states(self, cache: List[Any], on: bool = True) -> None:
        """Whether passes of a few tokens with ``cache`` keep what ``rewind`` needs."""
        for c in cache:
            if isinstance(c, ArraysCache):
                c.want_states = on

    def rewind(self, cache: List[Any], drop: int) -> None:
        """Take back the last ``drop`` tokens of the pass just made with ``cache`` (a pass of a few tokens, made after
        ``want_states``, through qwen4_fast's layers: a gated delta layer's state after each token is its kernel's).
        As the engine's own rewind: keys and values cut back (the indexer's are a KV cache too), a gated delta layer
        and the n-gram layer to the state after the last token kept."""
        if drop <= 0:
            return
        for c in cache:
            if not isinstance(c, ArraysCache):
                c.trim(drop)
                continue
            states = getattr(c, "token_states", None)
            if states is None:
                raise RuntimeError("a layer kept no state per token: the pass was not one to take back")
            old, new = c.token_conv
            keep = states.shape[0] - drop
            c[1] = states[keep - 1]
            c[0] = mx.contiguous(mx.concatenate([old, new[:, :keep]], axis=1)[:, -old.shape[1]:])

    def make_cache(self) -> List[Any]:
        """A layer's cache (a gated delta layer's two arrays, or attention's keys and values), then, where it has
        one, the indexer's keys (a KV cache of its own) or the n-gram layer's two arrays."""
        out = []
        for layer in self.layers:
            out.append(ArraysCache(size=2) if layer.is_linear else KVCache())
            if not layer.is_linear:
                out.append(KVCache())
            elif "ple" in layer:
                out.append(ArraysCache(size=2))
        mtp = getattr(self, "mtp", None)  # (the drafting head's, last, once it is the model's: Draft.bind)
        return out + mtp.make_cache() if mtp is not None and not getattr(self, "draft_off", False) else out


@dataclass
class ModelArgs(BaseModelArgs):
    model_type: str = "qwen4_moe"
    text_config: Dict[str, Any] = field(default_factory=dict)
    ngram_table: Optional[Dict[str, Any]] = None
    folder: Optional[str] = None  # where the build is (the n-gram table's files): set by ``locate``

    @classmethod
    def from_dict(cls, params):
        if "text_config" not in params:
            params = {"model_type": params.get("model_type", "qwen4_moe"), "text_config": params,
                      "ngram_table": params.get("ngram_table")}
        return super().from_dict(params)


class Model(nn.Module):
    checkpoint_tokens = TextModel.checkpoint_tokens  # (the server asks the loaded model)

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.language_model = TextModel(TextArgs.from_dict(args.text_config))

    def __call__(self, inputs: mx.array, cache: Optional[List[Any]] = None, **kwargs) -> mx.array:
        return self.language_model(inputs, cache)

    @property
    def layers(self):
        return self.language_model.layers

    def make_cache(self):
        return self.language_model.make_cache()

    def sanitize(self, weights: Dict[str, mx.array]) -> Dict[str, mx.array]:
        """The build's tensors (the release's names) under these modules' names; the norms stored as their distance
        from 1 get it added; the hashing's numbers go to the n-gram layer as they are; the drafting head, the vision
        tower, and sharded n-gram weights are left out."""
        out, consts = {}, {}
        for k, v in weights.items():
            if k.startswith(("mtp.", "model.visual.", "vision_tower.", "visual.")) or ".ngram_embedding.shards." in k:
                continue
            if k.endswith(".ngram_embedding.weight_scale"):
                self._ngram_weight_scale = float(v.astype(mx.float32).item())
                continue
            if k.split(".")[-1] in NGRAM_CONSTS:
                consts[k.split(".")[-1]] = np.array(v).astype(np.int64)
                continue
            if k.endswith(ZERO_CENTRED):
                v = (v.astype(mx.float32) + 1.0).astype(v.dtype)
            if k.startswith("model.language_model."):
                k = "language_model.model." + k[len("model.language_model."):]
            elif k.startswith("lm_head."):
                k = "language_model." + k
            out[k] = v
        if consts:
            self._ngram_consts = tuple(consts[n] for n in NGRAM_CONSTS)
            from . import LOADING  # (the folder mlx-lm is loading: locals.models.register's load_model)

            folder = self.args.folder or (LOADING[-1] if LOADING else None)
            if folder is not None:
                self.locate(folder)
        return out

    def locate(self, folder) -> None:
        """Give the n-gram layer its table (the build's ``ngram.i8`` or safetensors shards) and its hashing numbers."""
        folder = Path(folder)
        cfg = json.loads((folder / "config.json").read_text())
        spec = self.args.ngram_table or cfg.get("ngram_table")
        if spec is not None:
            table = NgramTable(folder, spec)
        else:
            table = SafetensorsNgramTable(folder, cfg.get("quantization"), getattr(self, "_ngram_weight_scale", 1.0))
        object.__setattr__(self.language_model, "_folder", str(folder))  # (where qwen4_fast finds the drafting head)
        for layer in self.layers:
            if "ple" in layer:
                layer.ple.table, layer.ple.consts = table, getattr(self, "_ngram_consts", None)
