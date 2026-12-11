"""Zyphra's ZAYA1.5-8B-Diffusion (``model_type: zaya``) in MLX operations: the reference computation.

What transformers' ``modeling_zaya.py`` computes (ZAYA1's network, which ZAYA1.5 keeps), and the part transformers
leaves out: the mask canvas and the draft heads of the release's diffusion decoding, as vLLM's ``vllm/models/zaya``
runs them. A layer is compressed convolutional attention, then a mixture of 16 experts of which a token takes one:

* **The residual stream is float32**; every sublayer runs in the weights' type and its output goes back through a
  scale and a bias of its own for each of the two (``ResidualScaling``).
* **Compressed convolutional attention** (``CCA``): queries of 8 heads and keys of 2, each 128 wide, are a causal
  convolution over the token's raw projections and the two tokens' before it (a depthwise tap pair, then a pair of
  128 x 128 matrices a head), plus a residual of the raw projections; both are scaled to length sqrt(128), the keys
  by a learned temperature, and rotated in their first 64 numbers. Half of a value is the token's own projection and
  half the previous token's. So a text's state besides its keys and values is two tokens' raw projections and one
  delayed value a layer (an ``ArraysCache`` beside each layer's ``KVCache``).
* **The router** reads 256 numbers of the token plus the previous layer's 256 (scaled), through a small MLP, and
  picks one of 17 classes: 16 experts and a class that skips them. The expert's output is weighted by the class's
  probability.
* **The canvas**: rows of mask tokens at the positions after an anchor token. They attend to the text up to the
  anchor and to each other, in both directions, and continue the anchor's convolution state without changing it.
  Row r's last hidden state, through the draft head (an output layer of its own), predicts the token at its
  position; a rank-256 Markov head adds a bias from the token drafted just before.

``single_forward`` is the release's decoding written out plainly: a pass verifies the drafts made from the last
pass's canvas and computes the next canvas, and the tokens it commits are the ones one-token steps would have.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.base import BaseModelArgs, create_attention_mask
from mlx_lm.models.cache import ArraysCache, KVCache
from mlx_lm.models.switch_layers import SwitchLinear, _gather_sort, _scatter_unsort


@dataclass
class ModelArgs(BaseModelArgs):
    model_type: str = "zaya"
    vocab_size: int = 262272
    hidden_size: int = 2048
    num_hidden_layers: int = 40
    num_attention_heads: int = 8
    num_key_value_heads: int = 2
    head_dim: int = 128
    moe_intermediate_size: int = 2048
    num_experts: int = 16
    num_experts_per_tok: int = 1
    router_hidden_size: int = 256
    cca_time0: int = 2
    cca_time1: int = 2
    rms_norm_eps: float = 1e-5
    rope_theta: float = 5000000.0
    partial_rotary_factor: float = 0.5
    rope_parameters: Optional[Dict[str, Any]] = None
    layer_types: Optional[List[str]] = None
    sliding_window: Optional[int] = None
    attention_bias: bool = False
    lm_head_bias: bool = False
    tie_word_embeddings: bool = True
    max_position_embeddings: int = 131072
    single_forward: Optional[Dict[str, Any]] = None
    eos_token_id: Any = 106
    bos_token_id: Optional[int] = 2
    pad_token_id: Optional[int] = 0

    def __post_init__(self):
        rope = (self.rope_parameters or {}).get("hybrid") or {}
        self.rope_theta = float(rope.get("rope_theta", self.rope_theta))
        self.partial_rotary_factor = float(rope.get("partial_rotary_factor", self.partial_rotary_factor))
        if any(t != "hybrid" for t in self.layer_types or []):
            raise ValueError("ZAYA layers with a sliding window are not supported")
        if self.num_experts_per_tok != 1 or (self.cca_time0, self.cca_time1) != (2, 2):
            raise ValueError("ZAYA: one expert a token and convolutions of two taps only")


class Norm(nn.Module):
    """RMS norm computed in float32, the weight applied in its own type (transformers' ZayaRMSNorm)."""

    def __init__(self, dims: int, eps: float):
        super().__init__()
        self.weight = mx.ones((dims,))
        self.eps = eps

    def __call__(self, x: mx.array) -> mx.array:
        y = x.astype(self.weight.dtype).astype(mx.float32)
        y = y * mx.rsqrt(mx.mean(mx.square(y), axis=-1, keepdims=True) + self.eps)
        return self.weight * y.astype(self.weight.dtype)


class ResidualScaling(nn.Module):
    def __init__(self, dims: int):
        super().__init__()
        self.hidden_states_scale = mx.ones((dims,))
        self.hidden_states_bias = mx.zeros((dims,))
        self.residual_scale = mx.ones((dims,))
        self.residual_bias = mx.zeros((dims,))

    def __call__(self, out: mx.array, residual: mx.array) -> mx.array:
        """``out`` in the weights' type, ``residual`` and the result in float32."""
        return ((out + self.hidden_states_bias) * self.hidden_states_scale).astype(mx.float32) + (
            residual + self.residual_bias.astype(mx.float32)) * self.residual_scale.astype(mx.float32)


class Taps(nn.Module):
    """A convolution's weight and bias under the release's names and shapes (PyTorch's Conv1d: out, in / groups, 2)."""

    def __init__(self, channels: int, width: int):
        super().__init__()
        self.weight = mx.zeros((channels, width, 2))
        self.bias = mx.zeros((channels,))


def rotate(x: mx.array, positions: mx.array, dims: int, theta: float) -> mx.array:
    """Rotary positions on the first ``dims`` numbers of the last axis (halves paired, as transformers'
    rotate_half), in float32; ``positions`` broadcast against x's axes before the last."""
    half = dims // 2
    inv = 1.0 / (theta ** (mx.arange(0, dims, 2, dtype=mx.float32) / dims))
    ang = positions.astype(mx.float32)[..., None] * inv
    cos, sin = mx.cos(ang), mx.sin(ang)
    a, b, rest = x[..., :half], x[..., half:dims], x[..., dims:]
    return mx.concatenate([a * cos - b * sin, b * cos + a * sin, rest], axis=-1)


def start_of(kv, rows: int) -> mx.array:
    """The position of each row's next token: the tokens its keys' cache has read (mlx-lm's ``offset``, a number for
    one text and a number a row for the engine's batch, whose rows may be padded on the left)."""
    off = 0 if kv is None else kv.offset
    return mx.broadcast_to(mx.array(off, dtype=mx.int32), (rows,)) if not isinstance(off, mx.array) else off.astype(mx.int32)


class CCA(nn.Module):
    """A token's queries, keys and values from its hidden state and the two tokens before it (``qkv_proj``)."""

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.heads, self.kv_heads, self.dims = args.num_attention_heads, args.num_key_value_heads, args.head_dim
        self.group = self.heads // self.kv_heads
        q, kv = self.heads * self.dims, self.kv_heads * self.dims
        self.q_proj = nn.Linear(args.hidden_size, q, bias=args.attention_bias)
        self.k_proj = nn.Linear(args.hidden_size, kv, bias=args.attention_bias)
        self.v_proj_current = nn.Linear(args.hidden_size, kv // 2, bias=args.attention_bias)
        self.v_proj_delayed = nn.Linear(args.hidden_size, kv // 2, bias=args.attention_bias)
        self.conv_qk_depthwise = Taps(q + kv, 1)
        self.conv_qk_grouped = Taps(q + kv, self.dims)

    def first_delayed(self, rows: int, dtype) -> mx.array:
        """The delayed half of a text's first value: ``v_proj_delayed`` of zeros."""
        bias = self.v_proj_delayed.get("bias")
        zero = mx.zeros((rows, self.kv_heads * self.dims // 2), dtype=dtype)
        return zero if bias is None else zero + bias

    def mix(self, seq: mx.array) -> mx.array:
        """The two convolutions over raw projections ``seq`` (B, N + 2, C): N tokens' (B, N, heads, dims), float32,
        each from its own raw projection and the two before it. The depthwise one's output is rounded to the
        weights' type, as PyTorch's is and as vLLM's kernel does."""
        B, n = seq.shape[0], seq.shape[1] - 2
        s = seq.astype(mx.float32)
        wd = self.conv_qk_depthwise.weight.astype(mx.float32)
        d = s[:, :-1] * wd[:, 0, 0] + s[:, 1:] * wd[:, 0, 1] + self.conv_qk_depthwise.bias.astype(mx.float32)
        d = d.astype(seq.dtype).astype(mx.float32).reshape(B, n + 1, -1, 1, self.dims)
        wg = self.conv_qk_grouped.weight.astype(mx.float32).reshape(-1, self.dims, self.dims, 2)  # (head, out, in, tap)
        y = d[:, :-1] @ wg[..., 0].swapaxes(-1, -2) + d[:, 1:] @ wg[..., 1].swapaxes(-1, -2)
        return y.squeeze(-2) + self.conv_qk_grouped.bias.astype(mx.float32).reshape(-1, self.dims)

    def heads_of(self, seq: mx.array) -> Tuple[mx.array, mx.array]:
        """(queries (B, N, 8, dims), keys (B, N, 2, dims)) before their norm, float32: the convolution plus the
        residuals (a query head's: the mean of its raw query and its key head's raw key; a key head's: the mean of
        its query heads' residuals)."""
        B, n = seq.shape[0], seq.shape[1] - 2
        raw = seq[:, 2:].astype(mx.float32)
        q0 = raw[..., : self.heads * self.dims].reshape(B, n, self.heads, self.dims)
        k0 = raw[..., self.heads * self.dims:].reshape(B, n, self.kv_heads, self.dims)
        qres = 0.5 * (q0 + mx.repeat(k0, self.group, axis=2))
        kres = qres.reshape(B, n, self.kv_heads, self.group, self.dims).mean(axis=3)
        y = self.mix(seq)
        return y[:, :, : self.heads] + qres, y[:, :, self.heads:] + kres

    def __call__(self, x: mx.array, state=None, canvas: Optional[Tuple[int, int]] = None):
        """``x`` (B, S + R, D): S tokens of the text, then R canvas rows that follow the token at index ``anchor``
        (``canvas`` = (R, anchor)). Returns (queries, keys, values) before the norm and the rotation, canvas rows
        last, and advances ``state`` (the last two raw projections, the last delayed value) by the S tokens only."""
        B, L, _ = x.shape
        R, anchor = canvas or (0, 0)
        S = L - R
        valid = state.make_mask(S) if state is not None else None
        if valid is not None:  # padding reads as zeros, as transformers' conv mask
            keep = valid if not R else mx.concatenate([valid, mx.ones((B, R), dtype=mx.bool_)], axis=1)
            x = mx.where(keep[..., None], x, mx.zeros_like(x))
        raw = mx.concatenate([self.q_proj(x), self.k_proj(x)], axis=-1)
        vc, vd = self.v_proj_current(x), self.v_proj_delayed(x)
        window = state[0] if state is not None and state[0] is not None else mx.zeros((B, 2, raw.shape[-1]), dtype=raw.dtype)
        delayed = state[1] if state is not None and state[1] is not None else self.first_delayed(B, vd.dtype)
        seq = mx.concatenate([window, raw[:, :S]], axis=1)
        q, k = self.heads_of(seq)
        vprev = mx.concatenate([delayed[:, None], vd[:, : S - 1]], axis=1)
        if R:
            a = anchor % S
            cq, ck = self.heads_of(mx.concatenate([seq[:, a + 1: a + 3], raw[:, S:]], axis=1))
            q, k = mx.concatenate([q, cq], axis=1), mx.concatenate([k, ck], axis=1)
            vprev = mx.concatenate([vprev, vd[:, a: a + 1], vd[:, S: L - 1]], axis=1)
        v = mx.concatenate([vc, vprev], axis=-1).reshape(B, L, self.kv_heads, self.dims)
        if state is not None:
            if state.lengths is not None:  # rows padded on the right: each row's state after its own last token
                ends = mx.clip(state.lengths, 0, S)
                new_window = mx.take_along_axis(seq, (ends[:, None] + mx.arange(2))[..., None], axis=1)
                new_delayed = mx.take_along_axis(mx.concatenate([delayed[:, None], vd[:, :S]], axis=1), ends[:, None, None], axis=1)[:, 0]
            else:
                new_window, new_delayed = seq[:, S: S + 2], vd[:, S - 1]
            if getattr(state, "want_states", False):  # (what taking back the pass's last tokens needs: ``rewind``)
                state.token_states, state.token_conv = vd[:, :S].swapaxes(0, 1), (window, raw[:, :S])
            state[0], state[1] = new_window, new_delayed
            state.advance(S)
        return q, k, v


class QKNorm(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.temp = mx.zeros((args.num_key_value_heads,))


class Attention(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.heads, self.kv_heads, self.dims = args.num_attention_heads, args.num_key_value_heads, args.head_dim
        self.scale = self.dims ** -0.5
        self.rope_dims = int(self.dims * args.partial_rotary_factor)
        self.theta = args.rope_theta
        self.qkv_proj = CCA(args)
        self.qk_norm = QKNorm(args)
        self.o_proj = nn.Linear(self.heads * self.dims, args.hidden_size, bias=args.attention_bias)

    def normed(self, q: mx.array, k: mx.array, positions: mx.array, dtype) -> Tuple[mx.array, mx.array]:
        """Queries and keys scaled to length sqrt(dims), the keys by their head's temperature, and rotated: float32
        to the end, then the weights' type (vLLM's kernel; transformers rounds after every step)."""
        size = self.dims ** 0.5
        q = q * (size / mx.maximum(mx.sqrt(mx.sum(mx.square(q), axis=-1, keepdims=True)), 1e-12))
        k = k * (size / mx.maximum(mx.sqrt(mx.sum(mx.square(k), axis=-1, keepdims=True)), 1e-12))
        k = k * self.qk_norm.temp.astype(mx.float32)[:, None]
        pos = positions[:, :, None]
        return (rotate(q, pos, self.rope_dims, self.theta).astype(dtype).transpose(0, 2, 1, 3),
                rotate(k, pos, self.rope_dims, self.theta).astype(dtype).transpose(0, 2, 1, 3))

    def attend(self, q: mx.array, keys: mx.array, values: mx.array, mask) -> mx.array:
        """(B, heads, N, dims): each query head over its key head's keys (MLX takes the two head counts as they
        are: a key head serves the query heads of its group)."""
        return mx.fast.scaled_dot_product_attention(q, keys, values, scale=self.scale, mask=mask)

    def __call__(self, x: mx.array, kv=None, state=None, canvas: Optional[Tuple[int, int]] = None) -> mx.array:
        B, L, _ = x.shape
        R, anchor = canvas or (0, 0)
        S = L - R
        start = start_of(kv, B)
        pos = start[:, None] + mx.arange(S)
        if R:
            a = anchor % S
            pos = mx.concatenate([pos, start[:, None] + a + 1 + mx.arange(R)], axis=1)
        q, k, v = self.qkv_proj(x, state, canvas)
        q, k = self.normed(q, k, pos, x.dtype)
        v = v.transpose(0, 2, 1, 3)
        mask = create_attention_mask(x[:, :S], kv)
        pads = getattr(kv, "left_padding", None)
        if kv is not None:
            keys, values = kv.update_and_fetch(k[:, :, :S], v[:, :, :S])
        else:
            keys, values = k[:, :, :S], v[:, :, :S]
        out = self.attend(q[:, :, :S], keys, values, mask)
        if R:
            # the canvas: the text's keys up to the anchor (not the drafts after it) and its own, in both directions
            seen = keys.shape[2] - S + a + 1
            cmask = None
            if pads is not None:
                cmask = mx.concatenate([mx.arange(seen)[None] >= pads[:, None], mx.ones((B, R), dtype=mx.bool_)], axis=1)[:, None, None]
            ck = mx.concatenate([keys[:, :, :seen], k[:, :, S:]], axis=2)
            cv = mx.concatenate([values[:, :, :seen], v[:, :, S:]], axis=2)
            out = mx.concatenate([out, self.attend(q[:, :, S:], ck, cv, cmask)], axis=2)
        return self.o_proj(out.transpose(0, 2, 1, 3).reshape(B, L, -1))


class RouterMLP(nn.Module):
    def __init__(self, dims: int, classes: int, eps: float):
        super().__init__()
        self.norm = Norm(dims, eps)
        self.fc1 = nn.Linear(dims, dims, bias=True)
        self.fc2 = nn.Linear(dims, dims, bias=True)
        self.out_proj = nn.Linear(dims, classes, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.out_proj(nn.gelu(self.fc2(nn.gelu(self.fc1(self.norm(x))))))


class Router(nn.Module):
    """One class a token of ``num_experts`` + 1 (the last skips the experts), from 256 numbers of the token plus the
    previous layer's (``router_states_scale``; not in the first layer)."""

    def __init__(self, args: ModelArgs, index: int):
        super().__init__()
        self.experts = args.num_experts
        self.down_proj = nn.Linear(args.hidden_size, args.router_hidden_size, bias=True)
        if index:
            self.router_states_scale = mx.ones((args.router_hidden_size,))
        self.router_mlp = RouterMLP(args.router_hidden_size, args.num_experts + 1, args.rms_norm_eps)
        self.balancing_biases = mx.zeros((args.num_experts + 1,))

    def __call__(self, x: mx.array, before: Optional[mx.array] = None):
        """(the chosen class's probability, 0 for the skip class; the expert, 0 for the skip class; the state the
        next layer's router reads)."""
        state = self.down_proj(x)
        if before is not None and "router_states_scale" in self:
            state = state + before * self.router_states_scale
        probs = mx.softmax(self.router_mlp(state).astype(mx.float32), axis=-1)
        pick = mx.argmax(probs + self.balancing_biases.astype(mx.float32), axis=-1)
        weight = mx.take_along_axis(probs, pick[..., None], axis=-1)[..., 0]
        skip = pick == self.experts
        return mx.where(skip, 0.0, weight).astype(x.dtype), mx.where(skip, 0, pick).astype(mx.uint32), state


class Experts(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.gate_up_proj = SwitchLinear(args.hidden_size, 2 * args.moe_intermediate_size, args.num_experts, bias=False)
        self.down_proj = SwitchLinear(args.moe_intermediate_size, args.hidden_size, args.num_experts, bias=False)

    def __call__(self, x: mx.array, pick: mx.array) -> mx.array:
        idx = pick[..., None]
        shape = x.shape
        many = idx.size >= 64  # (a prompt: each expert read once for all its tokens, as mlx-lm's switch layers)
        x = x[..., None, None, :]
        if many:
            x, idx, back = _gather_sort(x, idx)
        gate, up = mx.split(self.gate_up_proj(x, idx, sorted_indices=many), 2, axis=-1)
        y = self.down_proj(nn.silu(gate) * up, idx, sorted_indices=many)
        if many:
            y = _scatter_unsort(y, back, shape[:-1] + (1,))
        return y.squeeze((-2, -3))


class MoE(nn.Module):
    def __init__(self, args: ModelArgs, index: int):
        super().__init__()
        self.gate = Router(args, index)
        self.experts = Experts(args)

    def __call__(self, x: mx.array, before: Optional[mx.array] = None):
        weight, pick, state = self.gate(x, before)
        return self.experts(x, pick) * weight[..., None], state


class DecoderLayer(nn.Module):
    def __init__(self, args: ModelArgs, index: int):
        super().__init__()
        self.input_layernorm = Norm(args.hidden_size, args.rms_norm_eps)
        self.self_attn = Attention(args)
        self.post_attention_residual_scale = ResidualScaling(args.hidden_size)
        self.post_attention_layernorm = Norm(args.hidden_size, args.rms_norm_eps)
        self.mlp = MoE(args, index)
        self.post_mlp_residual_scale = ResidualScaling(args.hidden_size)

    def __call__(self, residual: mx.array, router=None, kv=None, state=None, canvas=None):
        out = self.self_attn(self.input_layernorm(residual), kv, state, canvas)
        residual = self.post_attention_residual_scale(out, residual)
        out, router = self.mlp(self.post_attention_layernorm(residual), router)
        return self.post_mlp_residual_scale(out, residual), router


class Body(nn.Module):
    """Tokens to their last hidden states, normed. ``cache``: two entries a layer (``Model.make_cache``).

    ``canvas`` = (rows, anchor): the pass also runs that many mask tokens after the token at index ``anchor`` of
    ``inputs`` (0: a decoding pass's first token; -1: a prompt's last) and leaves their hidden states in
    ``canvas_hidden`` (B, rows, D); the cache and the result are the text's alone. The engine, which calls the body
    as ``body(inputs, cache)``, asks for a canvas with ``ask_canvas`` before a pass (it holds for that pass only)."""

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.input_hidden_states_scale = mx.ones((args.hidden_size,))
        self.input_hidden_states_bias = mx.zeros((args.hidden_size,))
        self.layers = [DecoderLayer(args, i) for i in range(args.num_hidden_layers)]
        self.norm = Norm(args.hidden_size, args.rms_norm_eps)
        self._mask_token = (args.single_forward or {}).get("mask_token_id", 4)
        self._canvas_next: Optional[Tuple[int, int]] = None
        self._canvas_hidden: Optional[mx.array] = None
        self._fast = None  # (locals/zaya_fast.py's pass in kernels, where it takes one)

    @property
    def canvas_hidden(self) -> Optional[mx.array]:
        return self._canvas_hidden

    def ask_canvas(self, rows: int, anchor: int = 0) -> None:
        """The next pass runs a canvas of ``rows`` after its token at index ``anchor`` (0 rows: none)."""
        self._canvas_next = (rows, anchor) if rows else None

    def __call__(self, inputs: mx.array, cache: Optional[List[Any]] = None, canvas: Optional[Tuple[int, int]] = None) -> mx.array:
        canvas, self._canvas_next = canvas or self._canvas_next, None
        B, S = inputs.shape
        if self._fast is not None and cache is not None:
            h = self._fast(inputs, cache, canvas)
            if h is not None:
                if canvas:
                    self._canvas_hidden, h = h[:, S:], h[:, :S]
                return h
        if canvas:
            inputs = mx.concatenate([inputs, mx.full((B, canvas[0]), self._mask_token, dtype=inputs.dtype)], axis=1)
        h = (self.embed_tokens(inputs) + self.input_hidden_states_bias) * self.input_hidden_states_scale
        h, router = h.astype(mx.float32), None
        for i, layer in enumerate(self.layers):
            kv, state = (cache[2 * i], cache[2 * i + 1]) if cache is not None else (None, None)
            h, router = layer(h, router, kv, state, canvas)
        h = self.norm(h)
        if canvas:
            self._canvas_hidden, h = h[:, S:], h[:, :S]
        return h


class DraftHead(nn.Module):
    """The diffusion decoding's heads: a canvas row's hidden state to logits over the vocabulary (an output layer of
    its own), and the bias the token drafted just before adds to them (w1's row of that token, times w2)."""

    def __init__(self, args: ModelArgs):
        super().__init__()
        rank = args.single_forward.get("markov_rank", 256)
        self.output = nn.Linear(args.hidden_size, args.vocab_size, bias=False)
        self.markov_w1 = nn.Embedding(args.vocab_size, rank)
        self.markov_w2 = nn.Linear(rank, args.vocab_size, bias=False)

    def logits(self, hidden: mx.array) -> mx.array:
        return self.output(hidden)

    def bias(self, before: mx.array) -> mx.array:
        return self.markov_w2(self.markov_w1(before))


# The draft logits are divided by this before a draft is drawn and before it is verified (vLLM's default for the
# release's single-forward decoding, ``draft_temperature_scale``): it changes which drafts are kept, not the text's
# distribution. A build's config may carry its own (``single_forward.draft_temperature_scale``).
DRAFT_SCALE = 0.6


class Model(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.model = Body(args)
        if not args.tie_word_embeddings:
            self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=args.lm_head_bias)
        if args.single_forward:
            self.draft = DraftHead(args)

    def head(self, hidden: mx.array) -> mx.array:
        return self.model.embed_tokens.as_linear(hidden) if self.args.tie_word_embeddings else self.lm_head(hidden)

    def __call__(self, inputs: mx.array, cache: Optional[List[Any]] = None, input_embeddings=None) -> mx.array:
        return self.head(self.model(inputs, cache))

    @property
    def layers(self):
        return self.model.layers

    def make_cache(self) -> List[Any]:
        """A layer's keys and values, then its convolution state (two raw projections, a delayed value)."""
        out: List[Any] = []
        for _ in self.layers:
            out += [KVCache(), ArraysCache(size=2)]
        return out

    @staticmethod
    def want_states(cache: List[Any], on: bool = True) -> None:
        """Whether passes with ``cache`` keep what ``rewind`` needs."""
        for c in cache:
            if isinstance(c, ArraysCache):
                c.want_states = on
                if not on:
                    c.token_states = c.token_conv = None

    @staticmethod
    def rewind(cache: List[Any], drop: int) -> None:
        """Take back the last ``drop`` tokens of the pass just made with ``cache`` (after ``want_states``): keys and
        values cut back, a layer's convolution state to the one after the last token kept. (The engine's own rewind
        does the same from the same records.)"""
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
            c[0] = mx.concatenate([old, new[:, :keep]], axis=1)[:, -2:]

    def sanitize(self, weights: Dict[str, mx.array]) -> Dict[str, mx.array]:
        """The release's tensors under these modules' names (a build's already are: locals.convert_zaya): the
        experts' stacked matrices are switch layers' weights, the draft heads are ``draft.``, w2 is turned to a
        linear layer's (vocabulary, rank), and an output layer's copy of a tied embedding is left out."""
        names = {"diffusion_output_layer.weight": "draft.output.weight", "diffusion_markov_head.w1": "draft.markov_w1.weight",
                 "diffusion_markov_head.w2": "draft.markov_w2.weight"}
        out = {}
        for k, v in weights.items():
            if k.startswith("lm_head.") and self.args.tie_word_embeddings:
                continue
            if k.startswith(("diffusion_", "draft.")) and not self.args.single_forward:
                continue
            if k in names:
                v = v.T if k.endswith(".w2") else v
                k = names[k]
            elif k.endswith((".experts.gate_up_proj", ".experts.down_proj")):
                k += ".weight"
            out[k] = v
        return out


def calibrated(logits: mx.array, scale: float) -> mx.array:
    """Draft logits divided by the draft scale, in float32. The same numbers are drawn from and verified against."""
    return logits.astype(mx.float32) * (1.0 / scale)


def make_drafts(model: Model, canvas: mx.array, accepted: int, last: int, count: int, temp: float, scale: float, key=None):
    """The drafts after a pass that kept ``accepted`` drafts and then committed ``last``: canvas row
    ``accepted + 1 + i`` (its position is draft i's) through the draft head, plus the Markov bias of the token before
    (``last``, then each draft), a draft at a time. ``canvas``: (rows, D). Returns (the tokens, their logits
    (count, V) as drawn from: divided by the draft scale; the request's temperature is the caller's)."""
    count = min(count, canvas.shape[0] - 1 - accepted)
    if count <= 0:
        return [], None
    base = model.draft.logits(canvas[accepted + 1: accepted + 1 + count])
    toks, rows, before = [], [], last
    for i in range(count):
        row = calibrated(base[i] + model.draft.bias(mx.array([before]))[0], scale)
        if temp:
            k = None if key is None else mx.random.split(mx.random.key(int(key) + i))[0]
            before = int(mx.random.categorical(row * (1.0 / temp), key=k).item())
        else:
            before = int(mx.argmax(row).item())
        toks.append(before)
        rows.append(row)
    return toks, mx.stack(rows)


def verify(logits: mx.array, drafts: List[int], draft_logits: Optional[mx.array], temp: float, key=None) -> List[int]:
    """The drafts a pass keeps and the token after them. ``logits`` (len(drafts) + 1, V): the model's at the token
    before each draft and at the last draft. Greedy: drafts while each is the model's choice, then the model's.
    Sampled: a draft d drawn from q is kept with probability min(1, p(d) / q(d)); the first one refused is replaced
    by a draw from max(p - q, 0), renormalized (speculative sampling: every token follows p)."""
    logits = logits.astype(mx.float32)
    if not temp:
        own = mx.argmax(logits, axis=-1).tolist()
        kept = []
        for j, d in enumerate(drafts):
            if own[j] != d:
                return kept + [own[j]]
            kept.append(d)
        return kept + [own[len(drafts)]]
    p = mx.softmax(logits * (1.0 / temp), axis=-1)
    k1 = k2 = None
    if key is not None:
        k1, k2 = mx.random.split(mx.random.key(int(key)))
    n = len(drafts)
    if n:
        q = mx.softmax(draft_logits * (1.0 / temp), axis=-1)
        at = mx.array(drafts)
        ratio = (p[mx.arange(n), at] / mx.maximum(q[mx.arange(n), at], 1e-30)).tolist()
        u = mx.random.uniform(shape=(n,), key=k1).tolist()
        for j, d in enumerate(drafts):
            if u[j] >= ratio[j]:
                rest = mx.maximum(p[j] - q[j], 0.0)
                return drafts[:j] + [int(mx.random.categorical(mx.log(rest + 1e-30), key=k2).item())]
    return list(drafts) + [int(mx.random.categorical(mx.log(p[n] + 1e-30), key=k2).item())]


def single_forward(model: Model, prompt: List[int], max_tokens: int, temp: float = 0.0, drafts: Optional[int] = None,
                   rows: Optional[int] = None, scale: Optional[float] = None, seed: Optional[int] = None,
                   eos=()) -> Iterator[Tuple[List[int], int]]:
    """The release's single-forward decoding, plainly: yields (the tokens a pass commits, the drafts it verified).

    The prompt's pass runs a canvas after its last token and the model's own head gives the first token. Each
    later pass feeds the last committed token (the anchor), the drafts made from the last canvas, and a new canvas
    after the anchor; the model's logits at those rows verify the drafts; the rejected ones are taken back out of
    the cache. ``drafts`` 0 is plain decoding, a token a pass. Defaults: the block's rows, and a draft for every
    row a pass can use (7 of 16)."""
    block = model.args.single_forward or {}
    rows = block.get("block_size", 16) if rows is None else rows
    drafts = (rows - 2) // 2 if drafts is None else drafts
    scale = scale or block.get("draft_temperature_scale", DRAFT_SCALE)
    body, cache = model.model, model.make_cache()
    canvas = (rows, 0) if drafts else None
    h = body(mx.array([prompt]), cache, canvas=(rows, -1) if drafts else None)
    step = 0

    def key():
        return None if seed is None else seed * 1000003 + step * 64

    last = verify(model.head(h[0, -1:]), [], None, temp, key())[0]
    accepted, done = 0, 1
    yield [last], 0
    model.want_states(cache, bool(drafts))
    while done < max_tokens and last not in eos:
        step += 1
        made, qs = make_drafts(model, body.canvas_hidden[0], accepted, last, min(drafts, max_tokens - done - 1), temp, scale,
                               None if seed is None else key() + 1) if drafts else ([], None)
        h = body(mx.array([[last] + made]), cache, canvas=canvas)
        out = verify(model.head(h[0]), made, qs, temp, key())
        accepted = len(out) - 1
        for j, tok in enumerate(out[:-1]):
            if tok in eos:  # (a kept draft that ends the text: nothing after it is committed)
                out, accepted = out[: j + 1], j
                break
        model.rewind(cache, len(made) - accepted)
        last = out[-1]
        done += len(out)
        yield out, len(made)
