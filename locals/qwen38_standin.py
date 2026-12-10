"""A stand-in for Qwen3.8-Flash-Next's release: the same files, tensor names, shapes and number formats, with random
weights and as few experts a layer as asked for. Qwen4 only.

What convert_qwen38.py is tested on (tests/test_qwen38.py: a small one), and how a Mac is timed on the model's real
shapes before, or without, the 185 GB of its weights (locals/qwen38_check.py): a token's step reads the experts it
picks, 10 a layer, whichever they are, so a stand-in with 32 experts a layer where the model has 512 does a step's
work and reads a step's bytes in a sixteenth of the memory. Its text is noise.

``Standin`` is a source for ``convert_qwen38.convert_all``: each file is written when asked for and deleted once
converted.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import mlx.core as mx
import numpy as np

# Qwen3.8-Flash-Next's text model (its config.json, revision 7fb48d70 of Qwen/Qwen3.8-Flash-Next-FP8)
FLASH = dict(hidden_size=2560, num_hidden_layers=48, num_attention_heads=24, num_key_value_heads=2, head_dim=256,
             linear_num_value_heads=48, linear_num_key_heads=16, linear_key_head_dim=128, linear_value_head_dim=128,
             linear_conv_kernel_dim=4, num_experts=512, num_experts_per_tok=10, moe_intermediate_size=640,
             shared_expert_intermediate_size=640, full_attention_interval=4, hc_count=4, hc_lowrank=320,
             ple_layer_ids=[2], ple_embed_dim=2560, ple_conv_kernel_size=4, ngram_size=3, heads_per_ngram=8,
             indexer_n_heads=4, indexer_kv_heads=1, indexer_head_dim=128, indexer_budget=2048, indexer_compress_ratio=4,
             vocab_size=248320, eos_token_id=248044, bos_token_id=248044, rms_norm_eps=1e-6, partial_rotary_factor=0.25,
             max_position_embeddings=262144, output_gate_type="sigmoid", split_ngram_parts=128, tie_word_embeddings=False,
             rope_parameters={"mrope_interleaved": True, "mrope_section": [11, 11, 10], "partial_rotary_factor": 0.25,
                              "rope_theta": 10000000, "rope_type": "default"},
             mtp={"hybrid": True, "layer_types": ["full_attention"], "num_hidden_layers": 1, "rope_theta": 10000000})
# the sizes of its 16 n-gram heads (``ngram_heads_vocab_sizes`` in its weights): 320,001,446 rows in 128 parts
FLASH_NGRAM_SIZES = (20000003, 20000023, 20000033, 20000047, 20000059, 20000063, 20000069, 20000077, 20000081, 20000093,
                     20000107, 20000147, 20000153, 20000159, 20000161, 20000171)
BLOCK = 128
_PRIMES = (10007, 10009, 10037, 10039, 10061, 10067, 10069, 10079, 10091, 10093, 10099, 10103, 10111, 10133, 10139, 10141)


def e4m3_codes(x: mx.array) -> mx.array:
    """The 8-bit float (FP8 E4M3) nearest each value of ``x`` (|x| <= 448), as its byte."""
    a = mx.abs(x.astype(mx.float32))
    e = mx.clip(mx.floor(mx.log2(mx.maximum(a, 1e-30))), -6, 8)
    m = mx.round((a / mx.power(2.0, e) - 1) * 8)
    e, m = mx.where(m >= 8, e + 1, e), mx.where(m >= 8, 0, m)
    normal = mx.minimum((e + 7) * 8 + m, 0x7E)
    code = mx.where(a < 2.0 ** -6, mx.round(a * 512), normal)
    return (code + mx.where(x < 0, 128, 0)).astype(mx.uint8)


def write(path, tensors: dict) -> None:
    """A safetensors file from name -> (dtype name, shape, bytes)."""
    head, at = {}, 0
    for name, (kind, shape, data) in tensors.items():
        head[name] = {"dtype": kind, "shape": list(shape), "data_offsets": [at, at + len(data)]}
        at += len(data)
    text = json.dumps(head, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 8)
    with open(path, "wb") as f:
        f.write(len(text).to_bytes(8, "little"))
        f.write(text)
        for _, _, data in tensors.values():
            f.write(data)


class Standin:
    def __init__(self, staging, text: dict = None, experts: int = 32, seed: int = 0, tokenizer=None, sizes=None):
        """``text``: what differs from Qwen3.8-Flash-Next's text config; ``experts``: a layer's (at least the ones a
        token picks, a multiple of 32 for the fast path); ``tokenizer``: a folder whose tokenizer files to copy (the
        model's own are the release's; any Qwen tokenizer of the same vocabulary does for timing); ``sizes``: the n-gram
        heads' (small ones by default: FLASH_NGRAM_SIZES makes the release's 51 GB table)."""
        self.staging = Path(staging)
        self.staging.mkdir(parents=True, exist_ok=True)
        self.text = {**FLASH, **(text or {}), "num_experts": experts, "model_type": "qwen4_exp_text"}
        self.seed, self.tokenizer = seed, tokenizer
        self.repo = self.rev = None
        t = self.text
        if "layer_types" not in t:
            t["layer_types"] = ["linear_attention" if (i + 1) % t["full_attention_interval"] else "full_attention"
                                for i in range(t["num_hidden_layers"])]
        self.heads = 2 * t["heads_per_ngram"]
        self.sizes = list(sizes or _PRIMES[: self.heads])
        self.offsets = [int(v) for v in np.cumsum([0] + self.sizes[:-1])]
        self.rows = -(-sum(self.sizes) // t["split_ngram_parts"])  # a part's rows
        self.plan = self._plan()

    def name(self) -> str:
        return "a stand-in with random weights (locals/qwen38_standin.py)"

    # --- what each file holds: name -> (kind, shape), kind one of bf16, zero (a norm stored as its distance from
    # 1), one (a plain norm), f8 (an expert's weight), scale, i64:<what>, table (a part of the n-gram table)

    def _hyper(self, p: str, inject: bool = True) -> dict:
        t = self.text
        wide, r = t["hc_count"] * t["hidden_size"], t["hc_lowrank"]
        out = {p + "hc_norm.weight": ("zero", (wide,)), p + "input_mix_weight_down.weight": ("bf16", (r, wide)),
               p + "input_mix_weight_up.weight": ("bf16", (wide, r))}
        if inject:
            out[p + "block_inject_weight.weight"] = ("bf16", (t["hc_count"], wide))
        return out

    def _layer(self, p: str, kind: str) -> dict:
        t = self.text
        D, I = t["hidden_size"], t["moe_intermediate_size"]
        out = {**self._hyper(p + "attn_hyper_connection."), **self._hyper(p + "mlp_hyper_connection.")}
        if kind == "linear_attention":
            hv, hk, dk, dv = (t["linear_num_value_heads"], t["linear_num_key_heads"], t["linear_key_head_dim"], t["linear_value_head_dim"])
            C = 2 * hk * dk + hv * dv
            out.update({p + "linear_attn.A_log": ("bf16", (hv,)), p + "linear_attn.dt_bias": ("bf16", (hv,)),
                        p + "linear_attn.conv1d.weight": ("bf16", (C, 1, t["linear_conv_kernel_dim"])),
                        p + "linear_attn.in_proj_a.weight": ("bf16", (hv, D)), p + "linear_attn.in_proj_b.weight": ("bf16", (hv, D)),
                        p + "linear_attn.in_proj_qkv.weight": ("bf16", (C, D)), p + "linear_attn.in_proj_z.weight": ("bf16", (hv * dv, D)),
                        p + "linear_attn.norm.weight": ("one", (dv,)), p + "linear_attn.out_proj.weight": ("bf16", (D, hv * dv))})
        else:
            H, HK, DH = t["num_attention_heads"], t["num_key_value_heads"], t["head_dim"]
            IK = t["indexer_head_dim"]
            out.update({p + "self_attn.q_proj.weight": ("bf16", (2 * H * DH, D)), p + "self_attn.k_proj.weight": ("bf16", (HK * DH, D)),
                        p + "self_attn.v_proj.weight": ("bf16", (HK * DH, D)), p + "self_attn.o_proj.weight": ("bf16", (D, H * DH)),
                        p + "self_attn.q_norm.weight": ("zero", (DH,)), p + "self_attn.k_norm.weight": ("zero", (DH,)),
                        p + "self_attn.indexer.index_qk_proj.weight": ("bf16", ((t["indexer_n_heads"] + t["indexer_kv_heads"]) * IK, D)),
                        p + "self_attn.indexer.q_layernorm.weight": ("zero", (IK,)), p + "self_attn.indexer.k_layernorm.weight": ("zero", (IK,))})
        SI = t["shared_expert_intermediate_size"]
        out.update({p + "mlp.gate.weight": ("bf16", (t["num_experts"], D)), p + "mlp.shared_expert_gate.weight": ("bf16", (1, D)),
                    p + "mlp.shared_expert.gate_proj.weight": ("bf16", (SI, D)), p + "mlp.shared_expert.up_proj.weight": ("bf16", (SI, D)),
                    p + "mlp.shared_expert.down_proj.weight": ("bf16", (D, SI))})
        return out

    def _experts(self, p: str) -> tuple:
        """A layer's experts in two files, as the release has them; one expert's scale apart from its weight."""
        t = self.text
        D, I, E = t["hidden_size"], t["moe_intermediate_size"], t["num_experts"]
        first, second = {}, {}
        for e in range(E):
            for proj, shape in (("gate_proj", (I, D)), ("up_proj", (I, D)), ("down_proj", (D, I))):
                name = f"{p}mlp.experts.{e}.{proj}.weight"
                scale = (-(-shape[0] // BLOCK), -(-shape[1] // BLOCK))
                (first if e <= E // 2 else second)[name] = ("f8", shape)
                (first if e < E // 2 else second)[name + "_scale_inv"] = ("scale", scale)
        return first, second

    def _plan(self) -> dict:
        t = self.text
        D, n, P = t["hidden_size"], t["hc_count"], t["ple_embed_dim"]
        wide, m = n * D, "model.language_model."
        files = [{m + "embed_tokens.weight": ("bf16", (t["vocab_size"], D)), "lm_head.weight": ("bf16", (t["vocab_size"], D)),
                  **self._hyper(m + "hyper_connection_mixer.", inject=False),
                  "model.visual.patch_embed.proj.weight": ("bf16", (8, 3))}]
        ple = {i - 1 for i in t["ple_layer_ids"]}
        for i, kind in enumerate(t["layer_types"]):
            p = f"{m}layers.{i}."
            layer = self._layer(p, kind)
            if i in ple:
                e = p + "ple.ple_embedding."
                layer.update({p + "ple.key_proj.weight": ("bf16", (wide, P)), p + "ple.value_proj.weight": ("bf16", (D, P)),
                              p + "ple.norm_key.weight": ("zero", (wide,)), p + "ple.norm_query.weight": ("zero", (wide,)),
                              p + "ple.norm_conv.weight": ("zero", (wide,)), p + "ple.conv1d.weight": ("bf16", (wide, 1, t["ple_conv_kernel_size"])),
                              e + "layer_multipliers": ("i64:mult", (t["ngram_size"],)), e + "ngram_heads_offsets": ("i64:offsets", (self.heads,)),
                              e + "ngram_heads_vocab_sizes": ("i64:sizes", (self.heads,)), e + "ngram_embedding.weight_scale": ("tscale", (1,))})
                parts = t["split_ngram_parts"]
                for lo in range(0, parts, 32):
                    files.append({f"{e}ngram_embedding.shard_{k}.weight": ("table", (self.rows, P // self.heads))
                                  for k in range(lo, min(parts, lo + 32))})
            files.append(layer)
            files.extend(self._experts(p))
        head = {"mtp.pre_fc_norm_hidden.weight": ("zero", (wide,)), "mtp.pre_fc_norm_embedding.weight": ("zero", (D,)),
                "mtp.fc_hidden.weight": ("bf16", (D, D)), "mtp.fc_embedding.weight": ("bf16", (D, D)),
                **self._hyper("mtp.hyper_connection_mixer.", inject=False), **self._layer("mtp.layers.0.", "full_attention")}
        files.append(head)
        files.extend(self._experts("mtp.layers.0."))
        count = len(files)
        return {f"model-{i + 1:05d}-of-{count:05d}.safetensors": f for i, f in enumerate(files)}

    def _values(self, name: str, kind: str, shape: tuple, key) -> tuple:
        if kind.startswith("i64:"):
            vals = {"mult": [23703573157769, 20109073645365, 8052911324071][: shape[0]], "offsets": self.offsets, "sizes": self.sizes}[kind[4:]]
            return "I64", shape, np.array(vals, dtype=np.int64).tobytes()
        if kind == "tscale":
            return "BF16", shape, np.array(mx.array([2e-4]).astype(mx.bfloat16).view(mx.uint16)).tobytes()
        if kind == "table":  # (bytes as the release's: mostly mid exponents, never the two that are not numbers)
            codes = mx.random.randint(0, 0x7E, shape, key=key).astype(mx.uint8) | (mx.random.randint(0, 2, shape, key=mx.random.split(key)[0]).astype(mx.uint8) << 7)
            return "F8_E4M3", shape, np.array(codes).tobytes()
        if kind == "f8":
            std = 1.0 / float(np.sqrt(shape[-1]))
            w = mx.random.normal(shape, key=key) * std
            return "F8_E4M3", shape, np.array(e4m3_codes(w / self._scale(w, shape))).tobytes()
        if kind == "scale":  # (an expert's weight is drawn again from its name's key: its blocks' largest over 448)
            wshape = self._expert_shape(name)
            w = mx.random.normal(wshape, key=self._key(name[: -len("_scale_inv")])) * (1.0 / float(np.sqrt(wshape[-1])))
            s = self._blocks(w, wshape).astype(mx.bfloat16)
            return "BF16", shape, np.array(s.view(mx.uint16)).tobytes()
        if kind == "zero":
            a = mx.random.normal(shape, key=key) * 0.02
        elif kind == "one":
            a = 1.0 + mx.random.normal(shape, key=key) * 0.02
        elif name.endswith(("A_log", "dt_bias")):
            a = mx.random.normal(shape, key=key) * 0.5
        else:
            a = mx.random.normal(shape, key=key) * (1.0 / float(np.sqrt(shape[-1] if len(shape) == 2 else shape[-1] * shape[-2])))
        return "BF16", shape, np.array(a.astype(mx.bfloat16).view(mx.uint16)).tobytes()

    def _expert_shape(self, name: str) -> tuple:
        t = self.text
        D, I = t["hidden_size"], t["moe_intermediate_size"]
        return (D, I) if ".down_proj." in name else (I, D)

    @staticmethod
    def _blocks(w: mx.array, shape: tuple) -> mx.array:
        """A scale a block of 128 x 128: the block's largest magnitude over 448, as a bfloat16 holds it, rounded up."""
        rows, cols = -(-shape[0] // BLOCK), -(-shape[1] // BLOCK)
        pad = mx.pad(mx.abs(w), [(0, rows * BLOCK - shape[0]), (0, cols * BLOCK - shape[1])])
        top = pad.reshape(rows, BLOCK, cols, BLOCK).max(axis=(1, 3))
        return (top / 448.0 * 1.01).astype(mx.bfloat16).astype(mx.float32)

    def _scale(self, w: mx.array, shape: tuple) -> mx.array:
        s = self._blocks(w, shape)
        return mx.repeat(mx.repeat(s, BLOCK, axis=0), BLOCK, axis=1)[: shape[0], : shape[1]]

    def _key(self, name: str):
        import zlib

        return mx.random.key((self.seed << 32) ^ zlib.crc32(name.encode()))

    def config(self) -> dict:
        return {"architectures": ["Qwen4ExpForConditionalGeneration"], "model_type": "qwen4_exp", "text_config": dict(self.text),
                "vision_config": {"depth": 1}, "quantization_config": {"quant_method": "fp8", "weight_block_size": [BLOCK, BLOCK]}}

    def fetch(self, fname: str) -> str:
        path = self.staging / fname
        if fname == "config.json":
            path.write_text(json.dumps(self.config(), indent=2))
        elif fname == "model.safetensors.index.json":
            path.write_text(json.dumps({"weight_map": {k: f for f, names in self.plan.items() for k in names}}))
        elif fname in self.plan:
            write(path, {name: self._values(name, kind, shape, self._key(name)) for name, (kind, shape) in self.plan[fname].items()})
        elif self.tokenizer is not None and (Path(self.tokenizer) / fname).exists():
            import shutil

            shutil.copy(Path(self.tokenizer) / fname, path)
        elif fname == "generation_config.json":
            path.write_text(json.dumps({"eos_token_id": [self.text["eos_token_id"]]}))
        else:
            path.write_text("{}" if fname.endswith(".json") else "(a stand-in)\n")
        return str(path)

    def done(self, path: str) -> None:
        if os.path.basename(path) in self.plan:
            os.remove(path)
