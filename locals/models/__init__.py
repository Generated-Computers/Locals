"""Model architectures the installed mlx-lm does not have yet.

mlx-lm finds a model's code by importing ``mlx_lm.models.<model_type>``.
``register()`` puts each module here in that place, unless mlx-lm ships its
own: then mlx-lm's stays, so the stock engine (``mlx/<model>``) is still stock
mlx-lm. Locals's fast paths (``fuse.py``) patch either one.

Flint's 4-bit build as Recursive exports it (RecursiveSI/flint-int4, its
weights as bytes: ``defaults.streamed``) loads ``flint_streamed`` instead,
which reads the experts from the weight files as tokens need them (a 16 GB
Mac runs it): ``register()`` also has mlx-lm's ``load_model`` take that
module for such a folder.

LFM3's config.json points transformers' AutoConfig at Liquid's own Python
code, which transformers 5.19 does not have: loading the tokenizer asked in a
terminal whether to run it, and went on without after 15 s. ``register()``
gives transformers a plain config class for such a name instead, so it neither
asks nor runs that code (the tokenizer needs nothing from it).
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path

_MODULES = ("flint",  # Recursive's Flint (mlx-lm has it from ml-explore/mlx-lm#1998, unreleased)
            "lfm3",  # Liquid's LFM3 (no mlx-lm release has it yet)
            "inkling2_loop",  # Thinking Machines' Inkling 2 Mini (ml-explore/mlx-lm#2086, a draft)
            "qwen4_moe",  # Alibaba's Qwen4-35B-A3B (no mlx-lm release has it yet)
            "zaya")  # Zyphra's ZAYA1 and ZAYA1.5-8B-Diffusion (no mlx-lm release has them yet)
_CONFIGS = ("lfm3",  # model types whose config.json names remote code for AutoConfig
            "inkling2_loop",  # (transformers 5.19 does not know the type, and says so on every load)
            "qwen4_moe")


LOADING: list = []  # the folders mlx-lm's load_model is loading now (innermost last)


def register() -> None:
    for name in _MODULES:
        target = "mlx_lm.models." + name
        if target in sys.modules:
            continue
        try:
            found = importlib.util.find_spec(target) is not None
        except ModuleNotFoundError:
            found = False
        if not found:
            sys.modules[target] = importlib.import_module("." + name, __name__)
    _register_streamed()
    _register_configs()


def _register_configs() -> None:
    try:
        from transformers import AutoConfig, PretrainedConfig
        from transformers.models.auto.configuration_auto import CONFIG_MAPPING
    except ImportError:
        return
    for name in _CONFIGS:
        if name not in CONFIG_MAPPING:
            AutoConfig.register(name, type(name.capitalize() + "Config", (PretrainedConfig,),
                                           {"model_type": name, "__module__": __name__}))


def _muse_directed(model_path) -> bool:
    """Whether a folder is a Muse Glimmer build with a direction adapter (read from its config.json alone: mlx-lm's
    module for the type is imported only for such a folder)."""
    import json

    try:
        config = json.loads((Path(model_path) / "config.json").read_text())
    except (OSError, ValueError, TypeError):
        return False
    return (isinstance(config, dict) and config.get("model_type") == "muse_glimmer"
            and isinstance(config.get("adapter"), dict) and config["adapter"].get("kind") == "direction")


def _register_streamed() -> None:
    """mlx-lm's ``load_model``, with flint_streamed's classes for a folder whose experts stay in its files; its
    sanitize() needs the folder, which mlx-lm does not pass. A Muse Glimmer build with a direction adapter loads as
    models/muse_glimmer.py's classes (mlx-lm's own, with the directions). Any other folder loads as mlx-lm loads it."""
    import mlx_lm.utils as mlx_utils

    if getattr(mlx_utils.load_model, "_locals", False):
        return
    stock = mlx_utils.load_model

    def load_model(model_path, *args, **kwargs):
        from ..defaults import streamed

        if len(args) < 4 and "get_model_classes" not in kwargs and _muse_directed(model_path):
            from . import muse_glimmer

            # (Muse Glimmer with a direction adapter only: mlx-lm's own classes with the adapter's directions)
            kwargs["get_model_classes"] = lambda config: (muse_glimmer.Model, muse_glimmer.ModelArgs)
            return stock(model_path, *args, **kwargs)
        if len(args) >= 4 or "get_model_classes" in kwargs or not streamed(Path(model_path)):
            LOADING.append(Path(model_path))  # (Qwen4's sanitize() maps its n-gram table from the folder)
            try:
                return stock(model_path, *args, **kwargs)
            finally:
                LOADING.pop()
        from . import flint_streamed

        kwargs["get_model_classes"] = lambda config: (flint_streamed.Model, flint_streamed.ModelArgs)
        flint_streamed.MODEL_PATHS.append(Path(model_path))
        try:
            return stock(model_path, *args, **kwargs)
        finally:
            flint_streamed.MODEL_PATHS.pop()

    load_model._locals = True
    mlx_utils.load_model = load_model

    if not getattr(mlx_utils.load_tokenizer, "_locals", False):
        stock_tok = mlx_utils.load_tokenizer

        def load_tokenizer(model_path, tokenizer_config_extra=None, eos_token_ids=None):
            folder = Path(model_path)
            if folder.is_dir() and not (folder / "tokenizer.json").exists() and (folder / "tiktoken.model").exists():
                tcfg_path = folder / "tokenizer_config.json"
                if tcfg_path.exists():
                    import json

                    tcfg = json.loads(tcfg_path.read_text())
                    if tcfg.get("tokenizer_class") == "Qwen4Tokenizer":
                        return _load_qwen4_tokenizer(folder, tcfg, eos_token_ids)
            return stock_tok(model_path, tokenizer_config_extra, eos_token_ids=eos_token_ids)

        load_tokenizer._locals = True
        mlx_utils.load_tokenizer = load_tokenizer


def _load_qwen4_tokenizer(folder: Path, tcfg: dict, eos_token_ids=None):
    """Build a fast Qwen4 tokenizer from ``tiktoken.model`` and ``encoding_qwen4.py`` without extra dependencies."""
    import base64
    import re
    from mlx_lm.tokenizer_utils import BPEStreamingDetokenizer, TokenizerWrapper
    from tokenizers import AddedToken, Regex, Tokenizer, decoders, pre_tokenizers, processors
    from tokenizers.models import BPE
    from transformers import PreTrainedTokenizerFast
    from transformers.convert_slow_tokenizer import TikTokenConverter

    pat = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"

    class _Conv(TikTokenConverter):
        @staticmethod
        def load_tiktoken_bpe(url: str) -> dict[bytes, int]:
            return {
                base64.b64decode(t): int(r)
                for line in Path(url).read_text().splitlines() if line
                for t, r in [line.split()]
            }

    vocab_scores, merges = _Conv(vocab_file=str(folder / "tiktoken.model"), pattern=pat, add_prefix_space=False).extract_vocab_merges_from_model(str(folder / "tiktoken.model"))
    plain_tok = Tokenizer(BPE(vocab_scores, merges, fuse_unk=False))
    if hasattr(plain_tok.model, "ignore_merges"):
        plain_tok.model.ignore_merges = True
    plain_tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(pat), behavior="isolated", invert=False),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    plain_tok.decoder = decoders.ByteLevel()
    plain_tok.post_processor = processors.ByteLevel(trim_offsets=False)

    bpe_tok = Tokenizer.from_str(plain_tok.to_str())
    added = {int(k): v for k, v in (tcfg.get("added_tokens_decoder") or {}).items()}
    if added:
        bpe_tok.add_special_tokens([
            AddedToken(v["content"], **{f: bool(v.get(f, f == "special")) for f in ("lstrip", "rstrip", "single_word", "normalized", "special")})
            for _, v in sorted(added.items())
        ])
    special_map = {v["content"]: i for i, v in added.items()}
    special_re = re.compile("(" + "|".join(re.escape(k) for k in sorted(special_map, key=len, reverse=True)) + ")") if special_map else None
    hf = PreTrainedTokenizerFast(tokenizer_object=bpe_tok, eos_token=tcfg.get("eos_token", "<|im_end|>"),
                                 pad_token=tcfg.get("pad_token", "<|endoftext|>"), bos_token=tcfg.get("bos_token"))

    def tokenize_segment(text: str, *, allow_special: bool = False) -> list[int]:
        if not allow_special or special_re is None:
            return plain_tok.encode(text, add_special_tokens=False).ids
        out: list[int] = []
        for part in special_re.split(text):
            if part:
                out.extend([special_map[part]] if part in special_map else plain_tok.encode(part, add_special_tokens=False).ids)
        return out

    enc_path = folder / "encoding_qwen4.py"
    if enc_path.exists():
        spec = importlib.util.spec_from_file_location("encoding_qwen4", enc_path)
        assert spec is not None and spec.loader is not None
        enc_mod = importlib.util.module_from_spec(spec)
        sys.modules["encoding_qwen4"] = enc_mod
        spec.loader.exec_module(enc_mod)
        hf.tokenize_segment = tokenize_segment
        hf.chat_template = "<|im_start|><tool_call></tool_call><think></think>enable_thinking preserve_thinking reasoning_effort not in ('xhigh', 'high', 'low', 'off')"

        def apply_chat_template(conversation, tools=None, add_generation_prompt=True, tokenize=False,
                                enable_thinking=None, reasoning_effort=None, preserve_thinking=True, **kw):
            segs = enc_mod.Qwen4ChatEncoder(hf).encode(
                list(conversation), tools=tools, add_generation_prompt=add_generation_prompt,
                enable_thinking=enable_thinking, reasoning_effort=reasoning_effort, preserve_thinking=preserve_thinking)
            return [t for s in segs if s.text for t in tokenize_segment(s.text, allow_special=s.allow_special)] if tokenize else "".join(s.text for s in segs)

        hf.apply_chat_template = apply_chat_template
    return TokenizerWrapper(hf, BPEStreamingDetokenizer, eos_token_ids=eos_token_ids)
