"""Make Muse Glimmer 1.5's build: Meta's packed INT4 release as MLX's 4-bit groups, a file at a time.

    python -m locals.convert_muse [--out ~/models/Muse-Glimmer-1.5-30B-INT4-MLX-4bit] [--release FOLDER]
    python -m locals.convert_muse --adapter FILE.gguf --out DIR [--base BUILD]

The release (meta-models/Muse-Glimmer-1.5-30B-INT4, 16.0 GB) holds the weights Meta trained at 4 bits
(quantization-aware distillation from the bfloat16 model): for each of the language model's 418 linear layers and
its two tables a byte for two weights (the even column in the low half), and for every 256 weights of a row a
float16 scale and a float16 offset, w = (q + offset) * scale. Its three language-model files (14.4 GB) are read;
the fourth is the vision encoder, which Locals does not run. Without ``--release`` each file is downloaded, checked
against the hub's sha256, converted and deleted, so the disk holds the build and one of the release's files; with it
the files are read where they are. Resumable: a file whose output is done is skipped.

Nothing is rounded again: the build (14.8 GB) has the release's own 4-bit codes, their bytes unchanged (MLX packs
eight weights into a 32-bit word in the same order), in MLX's affine groups of 128, the largest its kernels take,
w = scale * q + bias: each scale of 256 weights is written for its two groups, and the bias is scale * offset in
float16. That product is the one thing rounded, to 11 bits where it has up to 22: under 1% of one step of the
4-bit grid, the same for a group's weights (``bias_error`` measures it; the dequantized weights are within 0.07%
of the release's formula, where the release's own rounding to bfloat16 is 0.17%). Re-quantizing the dequantized
weights in groups of 64 instead costs 3.1 to 3.7% of perplexity by Meta's own measure
(qat_quantization_spec.json). In groups of 64, which the engine's tuned kernels take, the scales and biases would
be 1.7 GB where these are 0.9: the model has a kernel path of its own for groups of 128 (``muse_fast.py``). The
norms are the release's, in float16 (bfloat16 values, held exactly), so that a layer's output keeps one type.

Tensor names are the release's (``model.language_model.layers.N...``, ``lm_head``), with MLX's ``.weight``,
``.scales`` and ``.biases``: mlx-lm's own ``muse_glimmer`` loads the build as it is.

``--adapter`` makes a build with a direction adapter beside the build it is applied to (``add_adapter``).
"""

import json
import os
import shutil
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

REPO = "meta-models/Muse-Glimmer-1.5-30B-INT4"
REV = "a40eef960bfbb0afd41ced4ba1fc168f46d968bf"
BUILD = "Muse-Glimmer-1.5-30B-INT4-MLX-4bit"
GS = 128  # MLX's largest group (muse_fast.GROUP); the release's is 256
RELEASE_GS = 256
SMALL = ["config.json", "generation_config.json", "model.safetensors.index.json", "packed_quant_config.json",
         "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "LICENSE", "USAGE_POLICY.md"]
TEXT = ("model.language_model.", "lm_head.")

# AtomicChat's edit of the same model: a rank-1 LoRA (GGUF) that takes one direction out of what each layer writes
ADAPTER_REPO = "AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF"
ADAPTER_REV = "bf8fdd74c85fb5203b6e015733f1a7621be8ac7d"
ADAPTER_FILE = "Muse-Glimmer-1.5-30B-Uncensored-LoRA.gguf"
ADAPTER_BUILD = "Muse-Glimmer-1.5-30B-Uncensored-INT4-MLX-4bit"
ADAPTER_FILES = "model-adapter.safetensors"


def unpack(packed: mx.array, scale: mx.array, offset: mx.array, group: int = GS):
    """A packed tensor of the release as MLX's (weight, scales, biases) in groups of ``group``: the codes' bytes as
    they are (N rows of K/2 bytes are N rows of K/8 32-bit words), each scale of 256 weights repeated for its
    256/group groups, and the bias scale * offset in the scales' float16."""
    n, half = packed.shape
    if packed.dtype != mx.uint8 or half % 4 or (2 * half) % RELEASE_GS or RELEASE_GS % group:
        raise ValueError(f"not a packed 4-bit tensor of the release: {packed.dtype} {tuple(packed.shape)}")
    if scale.shape != (n, 2 * half // RELEASE_GS) or offset.shape != scale.shape:
        raise ValueError(f"scales {tuple(scale.shape)} and offsets {tuple(offset.shape)} do not match {tuple(packed.shape)}")
    w = mx.view(packed, mx.uint32)
    rep = RELEASE_GS // group
    bias = (scale.astype(mx.float32) * offset.astype(mx.float32)).astype(mx.float16)
    return w, mx.repeat(scale.astype(mx.float16), rep, axis=1), mx.repeat(bias, rep, axis=1)


def bias_error(scale: mx.array, offset: mx.array) -> float:
    """The largest rounding of a bias, in steps of its group's 4-bit grid (the scale)."""
    s, o = scale.astype(mx.float32), offset.astype(mx.float32)
    exact = s * o
    return float(mx.max(mx.abs(exact.astype(mx.float16).astype(mx.float32) - exact) / mx.maximum(s, 1e-30)))


def convert_file(weights: dict, log=None, other=None) -> dict:
    """The language model's tensors of one file of the release, as the build's. A layer's codes, scales and offsets
    are not always in one file: ``other(name)`` gives a tensor of another file."""
    def part(name):
        return weights[name] if name in weights or other is None else other(name)

    out = {}
    for name in sorted(weights):
        if not name.startswith(TEXT):
            continue  # (the vision encoder, its adapter and projection)
        if name.endswith(".weight_packed"):
            prefix = name[: -len(".weight_packed")]
            scale, offset = part(prefix + ".weight_scale"), part(prefix + ".weight_offset")
            w, sc, bi = unpack(weights[name], scale, offset)
            mx.eval(w, sc, bi)
            out[prefix + ".weight"], out[prefix + ".scales"], out[prefix + ".biases"] = w, sc, bi
            if log is not None:
                log.write(f"{prefix} shape=({w.shape[0]}, {w.shape[1] * 8}) bias_rounding={bias_error(scale, offset):.5f} steps\n")
        elif name.endswith((".weight_scale", ".weight_offset")):
            continue
        else:
            out[name] = weights[name].astype(mx.float16)  # (the norms: bfloat16 values, exact in float16)
    return out

def fetch_adapter(folder=None) -> Path:
    """AtomicChat's adapter for Muse Glimmer 1.5 (9 MB), downloaded into ``folder`` (~/models/<its name>)."""
    from huggingface_hub import hf_hub_download

    folder = Path(folder) if folder else Path("~/models").expanduser() / ADAPTER_FILE[: -len(".gguf")]
    return Path(hf_hub_download(ADAPTER_REPO, ADAPTER_FILE, revision=ADAPTER_REV, local_dir=str(folder)))


def add_adapter(base: Path, adapter: Path, out: Path, log=print) -> None:
    """A build with an adapter that takes one direction out of what each layer writes, made beside ``base`` (its
    weight files linked, not copied: 3 MB more).

    Such an adapter is a rank-1 LoRA (GGUF, llama.cpp's names) on every layer's attention output and feed-forward
    output weights and on the embedding, whose B is a unit direction d and whose A is minus d times the weights:
    W + B A = (1 - d d') W, the layer's output without its part along d, before the norm that follows it (so d is
    the direction in the residual stream times that norm's weights, and differs between a layer's two places).
    AtomicChat's Muse-Glimmer-1.5-30B-Uncensored-LoRA is one, made from the bfloat16 weights: against this build's
    4-bit ones its A is -d'W to a cosine of 0.995 to 0.997. So nothing of it is added to weights it was not made
    from, and no weight is rounded again: the build keeps Meta's trained 4-bit weights as they are and only the 105
    directions (``model-adapter.safetensors``), and each output is cleared of its direction as the model runs
    (``models/muse_glimmer.py``), which leaves none of it where the adapter's own A leaves what the two sets of
    weights differ by.

    An adapter of another shape is refused, and so is an ``out`` that is ``base`` or has files of its own where
    ``base``'s are linked."""
    from .convert_inkling import read_gguf

    if out.resolve() == base.resolve():
        raise ValueError(f"{out} is the base build: the new build links its files, so it needs a folder of its own")
    if out.exists():
        own = [f.name for f in base.iterdir() if f.name not in ("config.json", "README.md") and not f.name.startswith((".", "_"))
               and (out / f.name).exists() and not (out / f.name).is_symlink()]
        if own:
            raise ValueError(f"{out} has files of its own where the base build's are linked ({', '.join(own[:3])}): "
                             "give --out a new folder")
    meta, T = read_gguf(adapter)
    if meta.get("general.architecture") != "muse-glimmer" or meta.get("adapter.type") != "lora":
        raise ValueError(f"{adapter}: not a LoRA adapter for muse-glimmer")
    config = json.loads((base / "config.json").read_text())
    if config.get("model_type") != "muse_glimmer" or config.get("adapter"):
        raise ValueError(f"{base}: not a Muse Glimmer build without an adapter")
    text = config.get("text_config", config)
    n_layers, dims = text["num_hidden_layers"], text["hidden_size"]
    weights = {}
    for f in sorted(base.glob("model*.safetensors")):
        weights.update(mx.load(str(f)))  # (lazy)
    q = config["quantization"]
    alpha = float(meta.get("adapter.lora_alpha", 1.0))

    def unit(name):
        if name not in T or T[name].size != dims:
            raise ValueError(f"{adapter}: no direction {name} of {dims} values: another kind of adapter")
        b = T[name].reshape(-1)
        if abs(float(np.linalg.norm(b)) * alpha - 1.0) > 1e-3:
            raise ValueError(f"{name}: not a unit direction (norm {np.linalg.norm(b):.4f}): another kind of adapter")
        return b / np.linalg.norm(b)

    def cosine(prefix, direction, want, on_output: bool, rows=16384):
        """The cosine of the adapter's A (``want``) with minus the direction times ``prefix``'s weights: of its
        outputs (d'W) or of its rows (an embedding's, W d)."""
        w, sc, bi = (weights[f"{prefix}.{k}"] for k in ("weight", "scales", "biases"))
        d, ref = mx.array(direction), mx.array(want.reshape(-1))
        dot = n1 = n2 = 0.0
        for a in range(0, w.shape[0], w.shape[0] if on_output else rows):  # (the embedding a few rows at a time)
            b = w.shape[0] if on_output else a + rows
            W = mx.dequantize(w[a:b], sc[a:b], bi[a:b], group_size=q["group_size"], bits=q["bits"]).astype(mx.float32)
            part = d @ W if on_output else W @ d
            r = ref if on_output else ref[a:b]
            dot, n1, n2 = dot - float((part * r).sum()), n1 + float((part * part).sum()), n2 + float((r * r).sum())
        return dot / (n1 * n2) ** 0.5

    new, worst, t0 = {}, 1.0, time.time()
    sites = (("attn_output", "self_attn.o_proj", "post_attention_layernorm"),
             ("ffn_down", "mlp.down_proj", "post_feedforward_layernorm"))
    for i in range(n_layers):
        for theirs, linear, norm in sites:
            d = unit(f"blk.{i}.{theirs}.weight.lora_b")
            cos = cosine(f"model.language_model.layers.{i}.{linear}", d, T[f"blk.{i}.{theirs}.weight.lora_a"], True)
            if cos < 0.98:
                raise ValueError(f"layer {i}, {theirs}: the adapter's A is not minus its direction times this build's "
                                 f"weights (cosine {cos:.3f})")
            worst = min(worst, cos)
            new[f"model.language_model.layers.{i}.{norm}.direction"] = mx.array(d)
    log(f"the directions of {n_layers} layers' two outputs (the adapter's A against these weights: a cosine of "
        f"{worst:.4f} at least; {time.time() - t0:.0f} s)")
    d = unit("token_embd.weight.lora_b")
    cos = cosine("model.language_model.embed_tokens", d, T["token_embd.weight.lora_a"], False)
    if cos < 0.98:
        raise ValueError(f"the embedding: the adapter's A is not minus the rows' part along its direction (cosine {cos:.3f})")
    new["model.language_model.embed_tokens.direction"] = mx.array(d)
    log(f"the embedding's direction (cosine {cos:.4f}; {time.time() - t0:.0f} s)")

    out.mkdir(parents=True, exist_ok=True)
    for f in base.iterdir():
        if f.name in ("config.json", "README.md") or f.name.startswith((".", "_")):
            continue
        link = out / f.name
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(f.resolve())
    mx.save_safetensors(str(out / ADAPTER_FILES), new, metadata={"format": "mlx"})
    config["adapter"] = {"kind": "direction", "name": meta.get("general.name"), "file": adapter.name, "base": base.name,
                         "layers": n_layers, "sites": len(new)}
    (out / "README.md").write_text(
        f"# Muse Glimmer 1.5 30B with a direction adapter, for Locals\n\n{base.name} (its weight files are linked "
        f"here) with the adapter {adapter.name} ({meta.get('general.name')}): each layer's two outputs and the embedding "
        f"are cleared of the adapter's direction as the model runs (python -m locals.convert_muse --adapter).\n\nThe "
        f"model is Apache-2.0; see LICENSE and USAGE_POLICY.md.\n")
    (out / "config.json").write_text(json.dumps(config, indent=2))
    log(f"wrote {out} ({sum(v.nbytes for v in new.values()) / 1e6:.1f} MB of its own; the rest is {base}'s)")


def convert_all(outdir, release=None, staging=None):
    from . import convert_qwen4 as base

    outdir = Path(outdir)
    staging = Path(staging) if staging else outdir / "_download"
    outdir.mkdir(parents=True, exist_ok=True)
    meta = outdir / "_convert"
    meta.mkdir(exist_ok=True)

    def get(fname):
        if release is not None:
            return str(Path(release) / fname)
        return base.fetch(fname, str(staging), REPO, REV)

    for f in SMALL:
        if not (meta / f).exists():
            shutil.copy(get(f), meta / f)
    index = json.loads((meta / "model.safetensors.index.json").read_text())["weight_map"]
    files = sorted({f for name, f in index.items() if name.startswith(TEXT)})
    outname = {f: f"model-{i + 1:05d}-of-{len(files):05d}.safetensors" for i, f in enumerate(files)}
    todo = [f for f in files if not (meta / (outname[f] + ".done")).exists()]
    print(f"{len(files)} files, {len(todo)} to do", flush=True)
    # A layer's scales and offsets may be in the file before or after its codes' (the release cuts its files
    # between them): those of a file whose codes are elsewhere are kept apart when the file is done (a few MB), and
    # a later file that is needed early is fetched then and stays until its own turn.
    opened: dict = {}

    def other(name):
        f = index[name]
        kept = meta / (outname[f] + ".kept.safetensors")
        if f not in opened:
            opened[f] = mx.load(str(kept)) if kept.exists() else mx.load(get(f))
        return opened[f][name]

    with open(meta / "convert_log.txt", "a") as log:
        for f in todo:
            t = time.time()
            p = get(f)
            weights = opened.pop(f, None) or mx.load(p)
            out = convert_file(weights, log, other)
            log.flush()
            mx.save_safetensors(str(outdir / outname[f]), out, metadata={"format": "mlx"})
            kept = {n: a for n, a in weights.items() if n.startswith(TEXT) and n.endswith((".weight_scale", ".weight_offset"))
                    and index[n.rsplit(".", 1)[0] + ".weight_packed"] != f
                    and not (meta / (outname[index[n.rsplit(".", 1)[0] + ".weight_packed"]] + ".done")).exists()}
            if kept:
                mx.eval(kept)
                mx.save_safetensors(str(meta / (outname[f] + ".kept.safetensors")), kept)
            (meta / (outname[f] + ".keys.json")).write_text(json.dumps({k: outname[f] for k in out}))
            (meta / (outname[f] + ".done")).write_text("")
            del weights, out, kept
            opened.pop(f, None)
            if release is None:
                os.remove(p)
            mx.clear_cache()
            print(f"converted {f} -> {outname[f]} in {time.time() - t:.0f} s", flush=True)
    for f in files:
        (meta / (outname[f] + ".kept.safetensors")).unlink(missing_ok=True)

    weight_map = {}
    for f in files:
        weight_map.update(json.loads((meta / (outname[f] + ".keys.json")).read_text()))
    cfg = json.loads((meta / "config.json").read_text())
    cfg.pop("quantization_config", None)  # (the release's "fractional_q4", which says: not for a loader of weights)
    cfg["quantization"] = {"group_size": GS, "bits": 4, "mode": "affine"}
    cfg["release"] = {"repo": REPO, "revision": REV, "weights": "the trained 4-bit codes, unchanged"}
    (outdir / "config.json").write_text(json.dumps(cfg, indent=2))
    total = sum((outdir / o).stat().st_size for o in set(weight_map.values()))
    (outdir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total}, "weight_map": dict(sorted(weight_map.items()))}, indent=2))
    for f in SMALL:
        if f not in ("config.json", "model.safetensors.index.json", "packed_quant_config.json"):
            shutil.copy(meta / f, outdir / f)
    (outdir / "README.md").write_text(
        f"# Muse Glimmer 1.5 30B, MLX, Meta's trained 4-bit weights, for Locals\n\nConverted from "
        f"https://huggingface.co/{REPO} (revision {REV}) with Locals (python -m locals.convert_muse).\n\nThe language "
        f"model only (no vision encoder). The 4-bit codes are the release's own, quantization-aware trained, their "
        f"bytes unchanged; MLX's affine groups of {GS} carry each of the release's scales of {RELEASE_GS} weights "
        f"{RELEASE_GS // GS} times, and the bias is scale * offset in float16.\n\nThe model is Apache-2.0; see LICENSE and "
        f"USAGE_POLICY.md.\n")
    print(f"done: {total / 1e9:.2f} GB of weights in {outdir}", flush=True)


def main(argv=None):
    import argparse

    ap = argparse.ArgumentParser(prog="python -m locals.convert_muse", description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=None, help=f"the build's folder (default: ~/models/{BUILD}; with --adapter, "
                                                f"~/models/{ADAPTER_BUILD})")
    ap.add_argument("--release", default=None, help="a folder that holds the release's files (default: download them)")
    ap.add_argument("--staging", default=None, help="where a downloaded file waits its turn (default: OUT/_download)")
    ap.add_argument("--adapter", default=None, help="a direction adapter (GGUF LoRA): makes --out from the build in "
                                                    "--base, without that direction ('atomicchat': AtomicChat's, downloaded)")
    ap.add_argument("--base", default=f"~/models/{BUILD}", help="the build an adapter is applied to")
    args = ap.parse_args(argv)
    if args.adapter:
        adapter = fetch_adapter() if args.adapter == "atomicchat" else Path(args.adapter).expanduser()
        add_adapter(Path(args.base).expanduser(), adapter, Path(args.out or f"~/models/{ADAPTER_BUILD}").expanduser())
        return
    convert_all(Path(args.out or f"~/models/{BUILD}").expanduser(),
                Path(args.release).expanduser() if args.release else None,
                Path(args.staging).expanduser() if args.staging else None)


if __name__ == "__main__":
    main()
