"""Make ZAYA1.5-8B-Diffusion's build: the bfloat16 release quantized a file at a time.

    python -m locals.convert_zaya [--out ~/models/ZAYA1.5-8B-Diffusion-MLX-mixed-4-8bit] [--release FOLDER]

The release (Zyphra/ZAYA1.5-8B-Diffusion) is 19.0 GB in 42 weight files: a layer a file (16 experts of 12.6M
parameters, 201M of a layer's 208M), the embedding (tied with the output layer), and the diffusion decoding's draft
heads. Without ``--release`` each file is downloaded, checked against the hub's sha256, converted and deleted, so
the disk holds the build and at most two of the release's files; with it the files are read where they are.
Resumable: a file whose output is done is skipped.

The build (MLX's affine groups of 64; 5.8 GB):

* the experts 4-bit: 8.05B of the model's 8.84B parameters, of which a token reads one in 16;
* attention's projections (queries, keys, the two halves of a value, the output; 5.2M a layer) and the embedding
  8-bit;
* the routers (0.66M a layer, three small linear layers after a 2,048 to 256 projection), the convolutions, the
  norms and the residual scales as released, bfloat16: a token's expert is the release's choice but for the
  layers before it;
* the draft heads: the output layer of the canvas 4-bit, the Markov head's two factors 8-bit (w2 stored
  transposed, as a linear layer's weight). They only draft: the text is the model's own output layer's.

Tensor names are the release's, except the experts' (``experts.gate_up_proj.weight``: a switch layer's) and the
draft heads' (``draft.output``, ``draft.markov_w1``, ``draft.markov_w2``).
"""

import json
import os
import shutil
import time
from pathlib import Path

import mlx.core as mx

from . import convert_qwen4 as base

REPO = "Zyphra/ZAYA1.5-8B-Diffusion"
REV = "78515d407392a24f39c3791254ec3e149de85153"
GS = 64
SMALL = ["config.json", "generation_config.json", "model.safetensors.index.json", "tokenizer.json", "tokenizer_config.json",
         "chat_template.jinja"]
ATTENTION = (".q_proj.weight", ".k_proj.weight", ".v_proj_current.weight", ".v_proj_delayed.weight", ".o_proj.weight")
DRAFT = {"diffusion_output_layer.weight": "draft.output", "diffusion_markov_head.w1": "draft.markov_w1",
         "diffusion_markov_head.w2": "draft.markov_w2"}


def quantize(prefix, w, bits, out, quant, log):
    wq, s, b = mx.quantize(w, group_size=GS, bits=bits)
    back = mx.dequantize(wq, s, b, group_size=GS, bits=bits).astype(mx.float32)
    wf = w.astype(mx.float32)
    err = mx.sqrt(mx.sum(mx.square(back - wf)) / mx.maximum(mx.sum(mx.square(wf)), 1e-30))
    mx.eval(wq, s, b, err)
    out[prefix + ".weight"], out[prefix + ".scales"], out[prefix + ".biases"] = wq, s, b
    quant[prefix] = {"group_size": GS, "bits": bits}
    log.write(f"{prefix} bits={bits} shape={tuple(w.shape)} rel_err={float(err):.5f}\n")


def convert(name, a, out, quant, log, bits):
    """One tensor of the release into ``out`` (and its bits into ``quant``, by its module's path in the model)."""
    if name in DRAFT:
        if name.endswith(".w2"):
            a = a.T  # (rank, vocabulary) -> a linear layer's (vocabulary, rank)
        quantize(DRAFT[name], a, bits["draft"] if name.startswith("diffusion_output") else bits["markov"], out, quant, log)
    elif name.endswith((".experts.gate_up_proj", ".experts.down_proj")):
        quantize(name, a, bits["experts"], out, quant, log)
    elif name.endswith(ATTENTION):
        quantize(name[: -len(".weight")], a, bits["attention"], out, quant, log)
    elif name == "model.embed_tokens.weight":
        quantize(name[: -len(".weight")], a, bits["embedding"], out, quant, log)
    elif name != "lm_head.weight":  # (tied: the embedding's)
        out[name] = a


def convert_all(outdir, release=None, staging=None, bits=None):
    outdir = Path(outdir)
    bits = {"experts": 4, "attention": 8, "embedding": 8, "draft": 4, "markov": 8, **(bits or {})}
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
    files = sorted(set(index.values()))
    outname = {f: f"model-{i + 1:05d}-of-{len(files):05d}.safetensors" for i, f in enumerate(files)}
    todo = [f for f in files if not (meta / (outname[f] + ".done")).exists()]
    print(f"{len(files)} files, {len(todo)} to do", flush=True)
    with open(meta / "quant_log.txt", "a") as log:
        for f in todo:
            t = time.time()
            p = get(f)
            weights = mx.load(p)
            out, quant = {}, {}
            for name in sorted(weights):
                convert(name, weights[name], out, quant, log, bits)
            log.flush()
            mx.save_safetensors(str(outdir / outname[f]), out, metadata={"format": "mlx"})
            (meta / (outname[f] + ".quant.json")).write_text(json.dumps(quant))
            (meta / (outname[f] + ".keys.json")).write_text(json.dumps({k: outname[f] for k in out}))
            (meta / (outname[f] + ".done")).write_text("")
            del weights, out
            if release is None:
                os.remove(p)
            mx.clear_cache()
            print(f"converted {f} -> {outname[f]} in {time.time() - t:.0f} s", flush=True)

    quant, weight_map = {}, {}
    for f in files:
        quant.update(json.loads((meta / (outname[f] + ".quant.json")).read_text()))
        weight_map.update(json.loads((meta / (outname[f] + ".keys.json")).read_text()))
    cfg = json.loads((meta / "config.json").read_text())
    qcfg = {"group_size": GS, "bits": 4, "mode": "affine", **{k: v for k, v in sorted(quant.items()) if v["bits"] != 4}}
    cfg["quantization"] = qcfg
    cfg["quantization_config"] = qcfg
    (outdir / "config.json").write_text(json.dumps(cfg, indent=2))
    total = sum((outdir / o).stat().st_size for o in set(weight_map.values()))
    (outdir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total}, "weight_map": dict(sorted(weight_map.items()))}, indent=2))
    for f in SMALL:
        if f not in ("config.json", "model.safetensors.index.json"):
            shutil.copy(meta / f, outdir / f)
    (outdir / "README.md").write_text(
        f"# ZAYA1.5-8B-Diffusion, MLX, mixed 4/8-bit, for Locals\n\nConverted from https://huggingface.co/{REPO} "
        f"(revision {REV}) with Locals (python -m locals.convert_zaya).\n\nAffine quantization, group size 64: experts "
        f"{bits['experts']}-bit; attention's projections {bits['attention']}-bit; the embedding (tied with the output "
        f"layer) {bits['embedding']}-bit; the draft head's output layer {bits['draft']}-bit and its Markov factors "
        f"{bits['markov']}-bit; routers, convolutions, norms and residual scales bfloat16 as released.\n\nThe model is "
        "Apache-2.0.\n")
    print(f"done: {total / 1e9:.2f} GB of weights in {outdir}", flush=True)


def main(argv=None):
    import argparse

    ap = argparse.ArgumentParser(prog="python -m locals.convert_zaya", description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default="~/models/ZAYA1.5-8B-Diffusion-MLX-mixed-4-8bit", help="the build's folder")
    ap.add_argument("--release", default=None, help="a folder that holds the release's files (default: download them)")
    ap.add_argument("--staging", default=None, help="where downloaded files wait their turn (default: OUT/_download)")
    for part, default in (("experts", 4), ("attention", 8), ("embedding", 8), ("draft", 4), ("markov", 8)):
        ap.add_argument(f"--{part}-bits", type=int, default=default, choices=(3, 4, 5, 6, 8))
    args = ap.parse_args(argv)
    out = Path(args.out).expanduser()
    convert_all(out, Path(args.release).expanduser() if args.release else None,
                Path(args.staging).expanduser() if args.staging else None,
                {p: getattr(args, f"{p}_bits") for p in ("experts", "attention", "embedding", "draft", "markov")})


if __name__ == "__main__":
    main()
