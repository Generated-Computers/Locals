"""Muse Glimmer with a direction adapter (Meta's Muse Glimmer 1.5; mlx-lm's own ``muse_glimmer`` is the model).

mlx-lm has the architecture, and a build without an adapter loads as mlx-lm's classes. A build made by
``python -m locals.convert_muse --adapter`` (its config has ``adapter: {"kind": "direction"}``) loads as these: the
same model, with 105 unit directions beside its weights (``model-adapter.safetensors``), one for each place that
writes into the residual stream:

* each layer's attention output and feed-forward output, cleared of its direction before the norm that follows it
  (``ClearedNorm``): y - d (d'y), which is what the adapter's LoRA does to the output weights, W + B A with B = d and
  A = -d'W, without touching the 4-bit weights Meta trained;
* a token's embedding, cleared of its direction before its norm (``ClearedEmbedding``).

``models.register`` has mlx-lm's ``load_model`` take this module for such a folder; the engine's gates see the
same name, ``muse_glimmer``, for both.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models import muse_glimmer as stock


@dataclass
class ModelArgs(stock.ModelArgs):
    adapter: Optional[dict] = None


def without(y: mx.array, direction: mx.array) -> mx.array:
    """``y`` without its part along the unit ``direction``: the product in float32 (6,656 terms), the rest in
    ``y``'s own type."""
    part = y.astype(mx.float32) @ direction.astype(mx.float32)
    return y - part[..., None].astype(y.dtype) * direction.astype(y.dtype)


class ClearedNorm(stock.CenteredRMSNorm):
    """A layer's norm after its attention or its feed-forward, its input first cleared of the adapter's direction."""

    def __init__(self, dim: int, eps: float):
        super().__init__(dim, eps)
        self.direction = mx.zeros((dim,))

    def __call__(self, x: mx.array) -> mx.array:
        return super().__call__(without(x, self.direction))


class ClearedEmbedding(nn.Embedding):
    """The token embedding, each row cleared of the adapter's direction as it is read."""

    def __init__(self, num_embeddings: int, dims: int):
        super().__init__(num_embeddings, dims)
        self.direction = mx.zeros((dims,))

    def __call__(self, x: mx.array) -> mx.array:
        return without(super().__call__(x), self.direction)

    def to_quantized(self, group_size: int = 64, bits: int = 4, mode: str = "affine"):
        return ClearedQuantizedEmbedding.from_embedding(self, group_size, bits, mode)


class ClearedQuantizedEmbedding(nn.QuantizedEmbedding):
    def __call__(self, x: mx.array) -> mx.array:
        return without(super().__call__(x), self.direction)

    @classmethod
    def from_embedding(cls, embedding, group_size: int = 64, bits: int = 4, mode: str = "affine"):
        n, dims = embedding.weight.shape
        out = cls(n, dims, group_size, bits, mode=mode)
        out.direction = embedding.direction
        return out


class Model(stock.Model):
    def __init__(self, args: ModelArgs):
        super().__init__(args)
        if not (args.adapter or {}).get("kind") == "direction":
            raise ValueError("models/muse_glimmer.py is Muse Glimmer with a direction adapter: a build without one is "
                             "mlx-lm's own muse_glimmer")
        dim = args.hidden_size
        for layer in self.model.layers:
            layer.post_attention_layernorm = ClearedNorm(dim, args.post_norm_eps)
            layer.post_feedforward_layernorm = ClearedNorm(dim, args.post_norm_eps)
        self.model.embed_tokens = ClearedEmbedding(args.vocab_size, dim)

