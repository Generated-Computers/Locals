"""Make Inkling 2 Mini's build for Locals from Thinking Machines' release.

    python -m locals.convert_inkling [--src ~/models/Inkling-2-Mini] [--out ~/models/Inkling-2-Mini-MLX-nvfp4]
    python -m locals.convert_inkling --repo thinkingmachines/Inkling-2-Mini-Base [--link]

The release (thinkingmachines/Inkling-2-Mini, 19.5 GB) has the routed experts in NVFP4 in layers 0 to 19 and in
MXFP8 in layers 20 to 23, and everything else in bfloat16. Its maker asks for 32 GB; the build is 15.6 GB:

* the experts of layers 0 to 19 as released, bit for bit;
* the experts of layers 20 to 23 in NVFP4 like the others, each block of 16 with the scale that loses least
  (``--tail mxfp8`` keeps them as released: 17.5 GB, for a Mac with 32 GB);
* attention's six projections, the embedding and the output layer 8-bit (affine, groups of 64; ``--attention-bits``
  and ``--head-bits`` choose others);
* everything else as released, the routers and the loop's gates in float32 as the model computes them.

Text only: the vision tower is left out. The bundled draft model (``mtp.safetensors``, 0.64 GB) goes in as released
unless ``--no-draft`` (``--draft-only`` adds it to a build already made). ``--src`` is downloaded if it is not there.

``--repo`` names another release of the same model: Inkling 2 Mini Base (thinkingmachines/Inkling-2-Mini-Base, the
checkpoint before post-training: the same tensors with other values, no draft model and no chat template), whose
folders are ``~/models/Inkling-2-Mini-Base`` and ``~/models/Inkling-2-Mini-Base-MLX-nvfp4``.

``--link`` leaves the experts of layers 0 to 19 where they are, in the release's file, which the build links: the
build is 4.1 GB of its own instead of 15.6, and the release's folder has to stay. For a disk that cannot hold the
release and a whole build at once (35 GB), or a release that is kept anyway.
"""

import json
import shutil
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

REPO = "thinkingmachines/Inkling-2-Mini"
BASE_REPO = "thinkingmachines/Inkling-2-Mini-Base"  # (the checkpoint before post-training: --repo)
LINK = "model-release.safetensors"  # (--link: the release's weight file, linked into the build under this name)
WEIGHTS = "model-00001-of-00001.safetensors"
DRAFT = "mtp.safetensors"
SMALL = ["config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
         "chat_template.jinja"]
GS = 64
ATTENTION = tuple(f".self_attn.{n}_proj.weight" for n in ("q", "k", "v", "r", "o", "gate"))
HEAD = ("lm_head.weight", "model.language_model.embed_tokens.weight")

_codes = np.arange(127)
_e, _m = _codes >> 3, _codes & 7
E4M3 = mx.array(np.where(_e == 0, _m / 8 * 2.0**-6, (1 + _m / 8) * 2.0 ** (_e - 7)).astype(np.float32))  # by code
E2M1 = mx.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=mx.float32)  # the 4-bit values' magnitudes, by their low 3 bits
_EDGES = mx.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5], dtype=mx.float32)  # halfway between them


def _fp4(x: mx.array):
    """The 4-bit codes of ``x`` (already divided by its scale) and the values they stand for."""
    mag = (mx.abs(x)[..., None] > _EDGES).sum(axis=-1)
    return mag + 8 * (x < 0), E2M1[mag] * mx.sign(x)


def nvfp4(w: mx.array, shifts=range(-3, 4)):
    """One expert's matrix (rows, n) in NVFP4 with its own global scale, as MLX reads it: the packed 4-bit weights
    (rows, n / 8) uint32, the 8-bit scales (rows, n / 16), the global scale, and the relative error. The scale of
    each block of 16 is the 8-bit float, among those next to the block's largest weight over 6, that loses least
    (MLX's quantizer takes the nearest: 10% more error on these weights)."""
    rows, n = w.shape
    g = mx.abs(w).max()
    k = g / 2688.0
    b = w.reshape(rows, n // 16, 16)
    near = mx.argmin(mx.abs((mx.abs(b).max(axis=-1) / 6 / k)[..., None] - E4M3), axis=-1).astype(mx.int32)
    best, code = None, None
    for d in shifts:
        c = mx.clip(near + d, 1, 126)
        s = E4M3[c][..., None] * k
        err = mx.square(_fp4(b / s)[1] * s - b).sum(axis=-1)
        if best is None:
            best, code = err, c
        else:
            better = err < best
            best, code = mx.where(better, err, best), mx.where(better, c, code)
        mx.eval(best, code)
    nib, _ = _fp4(b / (E4M3[code][..., None] * k))
    nib = np.array(nib.reshape(rows, n // 2, 2).astype(mx.uint8))
    packed = mx.array((nib[..., 0] | (nib[..., 1] << 4)).view(np.uint32))  # low nibble first
    rel = mx.sqrt(best.sum() / mx.square(w).sum())
    return packed, code.astype(mx.uint8), g, rel


def tail_nvfp4(weight: mx.array, scales: mx.array, log):
    """A layer's MXFP8 experts (the bytes as uint32, the scales of each 32) in NVFP4 with a scale per expert."""
    ws, ss, gs, rels = [], [], [], []
    for e in range(weight.shape[0]):
        w = mx.dequantize(weight[e], scales[e], None, group_size=32, bits=8, mode="mxfp8", dtype=mx.float32)
        q, s, g, rel = nvfp4(w)
        if e == 0:  # MLX reads back what was meant
            back = mx.dequantize(q, s, None, group_size=16, bits=4, mode="nvfp4", global_scale=g, dtype=mx.float32)
            mine = mx.sqrt(mx.square(back - w).sum() / mx.square(w).sum())
            assert abs(float(mine) - float(rel)) < 1e-4, (float(mine), float(rel))
        mx.eval(q, s, g, rel)
        ws.append(q), ss.append(s), gs.append(g), rels.append(float(rel))
    log(f"  NVFP4 from MXFP8: relative error {np.mean(rels):.4f} (worst expert {np.max(rels):.4f})")
    return mx.stack(ws), mx.stack(ss), mx.stack(gs).astype(mx.float32)


def add_draft(src: Path, out: Path, config: dict, draft_config: dict, log=print) -> None:
    """The release's draft model as the build's last weight file, as released (bfloat16, 0.64 GB), under ``mtp.``;
    the build's config names it (``draft_config``), and the model then has it (inkling2_loop.Model.mtp)."""
    weights = {"mtp." + k: v for k, v in mx.load(str(src / DRAFT)).items()}
    mx.save_safetensors(str(out / "model-draft.safetensors"), weights, metadata={"format": "mlx"})
    config["draft_config"] = draft_config
    log(f"wrote model-draft.safetensors: {sum(v.nbytes for v in weights.values()) / 1e9:.2f} GB")


def read_gguf(path) -> tuple:
    """(metadata, {name: float32 array}) of a GGUF file whose tensors are plain floats, as an adapter's are. GGUF
    lists a tensor's dimensions innermost first; the arrays have them the other way round, as weights do."""
    import struct

    scalars = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
    floats = {0: np.float32, 1: np.float16}
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError(f"{path} is no GGUF file")
        _, n_tensors, n_meta = struct.unpack("<IQQ", f.read(20))

        def text():
            return f.read(struct.unpack("<Q", f.read(8))[0]).decode("utf-8", "replace")

        def value(kind):
            if kind == 8:
                return text()
            if kind == 9:
                item, n = struct.unpack("<IQ", f.read(12))
                return [value(item) for _ in range(n)]
            return struct.unpack("<" + scalars[kind], f.read(struct.calcsize(scalars[kind])))[0]

        meta = {}
        for _ in range(n_meta):
            key = text()
            meta[key] = value(struct.unpack("<I", f.read(4))[0])
        table = []
        for _ in range(n_tensors):
            name = text()
            n_dims = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack("<" + "Q" * n_dims, f.read(8 * n_dims))
            kind, offset = struct.unpack("<IQ", f.read(12))
            if kind not in floats:
                raise ValueError(f"{name}: tensor type {kind} (only float32 and float16 adapters are read)")
            table.append((name, dims, kind, offset))
        align = meta.get("general.alignment", 32)
        base = (f.tell() + align - 1) // align * align
        tensors = {}
        for name, dims, kind, offset in table:
            f.seek(base + offset)
            n = int(np.prod(dims)) if dims else 1
            a = np.frombuffer(f.read(n * np.dtype(floats[kind]).itemsize), dtype=floats[kind])
            tensors[name] = a.reshape(tuple(reversed(dims))).astype(np.float32)
    return meta, tensors


def add_adapter(base: Path, adapter: Path, out: Path, log=print) -> None:
    """A build with an adapter that takes one direction out of what each layer writes, made beside ``base`` (its
    weight files linked, not copied: 0.7 GB more).

    Such an adapter is a rank-1 LoRA (GGUF, llama.cpp's names) on every layer's attention output and experts' output
    and on the embedding, whose B is a unit direction d, the same for a layer's attention and its 128 experts, and
    whose A is minus d times the weights: W + B A = (1 - d d') W, the layer's output without its part along d.
    (AtomicChat's Inkling-2-Mini-Uncensored-LoRA is one: against this build's own 8-bit attention weights its A is
    -d'W to a cosine of 0.99997.) So nothing of it need be added to weights it was not made from:

    * attention's output weights and the embedding are written again without the direction, at their own bits;
    * the experts stay as they are, 4-bit as released, and their summed output is cleared of the direction as the
      model runs (``inkling2_loop.without``; the direction is each layer's ``mlp.ablate``).

    An adapter of another shape is refused, and so is an ``out`` that is ``base`` or has files of its own where
    ``base``'s are linked (a link put in a file's place deleted the file: ``--out`` left as the base build's folder
    took its weights)."""
    if out.resolve() == base.resolve():
        raise ValueError(f"{out} is the base build: the new build links its files, so it needs a folder of its own")
    if out.exists():
        own = [f.name for f in base.iterdir() if f.name != "config.json" and not f.name.startswith(".")
               and (out / f.name).exists() and not (out / f.name).is_symlink()]
        if own:
            raise ValueError(f"{out} has files of its own where the base build's are linked ({', '.join(own[:3])}): "
                             "give --out a new folder")
    meta, T = read_gguf(adapter)
    if meta.get("general.architecture") != "inkling2_loop" or meta.get("adapter.type") != "lora":
        raise ValueError(f"{adapter}: not a LoRA adapter for inkling2_loop")
    config = json.loads((base / "config.json").read_text())
    files = sorted(base.glob("model*.safetensors"))
    weights = {}
    for f in files:
        weights.update(mx.load(str(f)))  # (lazy)
    n_layers = config["text_config"]["num_hidden_layers"] if "text_config" in config else config["num_hidden_layers"]
    alpha = float(meta.get("adapter.lora_alpha", 1.0))

    def unit(name):
        b = T[name].reshape(-1)
        if abs(float(np.linalg.norm(b)) * alpha - 1.0) > 1e-3:
            raise ValueError(f"{name}: not a unit direction (norm {np.linalg.norm(b):.4f}): another kind of adapter")
        return b / np.linalg.norm(b)

    group = int(config["quantization"]["group_size"])

    def requantized(prefix, direction, on_output: bool, want, rows=16384):
        """``prefix``'s quantized matrix without ``direction``, and the cosine of what is taken out with the
        adapter's A (``want``): out of its outputs ((1 - dd')W) or out of its rows (an embedding's)."""
        w, sc, bi = (weights[f"{prefix}.{k}"] for k in ("weight", "scales", "biases"))
        bits = 32 * w.shape[1] // (sc.shape[1] * group)
        d, ref = mx.array(direction), mx.array(want.reshape(-1))
        outs, dot, n1, n2 = [], 0.0, 0.0, 0.0
        for a in range(0, w.shape[0], w.shape[0] if on_output else rows):  # (the embedding a few rows at a time)
            b = w.shape[0] if on_output else a + rows
            W = mx.dequantize(w[a:b], sc[a:b], bi[a:b], group_size=group, bits=bits).astype(mx.float32)
            part = d @ W if on_output else W @ d  # (along d: of each input's output, or of each row)
            r = ref if on_output else ref[a:b]
            dot, n1, n2 = dot + float((part * r).sum()), n1 + float((part * part).sum()), n2 + float((r * r).sum())
            W = W - (d[:, None] * part[None, :] if on_output else part[:, None] * d[None, :])
            # (scales and biases in the build's own type: in float32 the layer's output is float32, and from the
            # embedding on the whole model ran so, a quarter slower)
            q = mx.quantize(W, group_size=group, bits=bits)
            outs.append((q[0], q[1].astype(sc.dtype), q[2].astype(bi.dtype)))
            mx.eval(outs[-1])
        return [mx.concatenate([o[i] for o in outs]) for i in range(3)], dot / (n1 * n2) ** 0.5

    new, t0 = {}, time.time()
    for i in range(n_layers):
        d = unit(f"blk.{i}.attn_output.weight.lora_b")
        eb = T[f"blk.{i}.ffn_down_exps.weight.lora_b"].reshape(-1, d.shape[0])
        if float(np.abs(eb @ d - 1.0).max()) > 1e-3:
            raise ValueError(f"layer {i}: the experts' direction is not attention's: another kind of adapter")
        prefix = f"model.language_model.layers.{i}.self_attn.o_proj"
        (w, sc, bi), cos = requantized(prefix, d, True, T[f"blk.{i}.attn_output.weight.lora_a"])
        if cos > -0.99:
            raise ValueError(f"layer {i}: the adapter's A is not minus its direction times this build's weights (cosine {cos:.3f})")
        new.update({f"adapted.{prefix}.weight": w, f"adapted.{prefix}.scales": sc, f"adapted.{prefix}.biases": bi,
                    f"model.language_model.layers.{i}.mlp.ablate": mx.array(d)})
    log(f"attention's output weights of {n_layers} layers without their direction ({time.time() - t0:.0f} s)")
    prefix = "model.language_model.embed_tokens"
    (w, sc, bi), cos = requantized(prefix, unit("token_embd.weight.lora_b"), False, T["token_embd.weight.lora_a"])
    if cos > -0.99:
        raise ValueError(f"the embedding: the adapter's A is not minus the rows' part along its direction (cosine {cos:.3f})")
    new.update({f"adapted.{prefix}.weight": w, f"adapted.{prefix}.scales": sc, f"adapted.{prefix}.biases": bi})
    log(f"the embedding without its direction ({time.time() - t0:.0f} s)")

    out.mkdir(parents=True, exist_ok=True)
    for f in base.iterdir():
        if f.name == "config.json" or f.name.startswith("."):
            continue
        link = out / f.name
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(f.resolve())
    mx.save_safetensors(str(out / "model-adapter.safetensors"), new, metadata={"format": "mlx"})
    config["adapter"] = {"kind": "direction", "name": meta.get("general.name"), "file": adapter.name, "base": base.name,
                         "layers": n_layers}
    (out / "config.json").write_text(json.dumps(config, indent=2))
    log(f"wrote {out} ({sum(v.nbytes for v in new.values()) / 1e9:.2f} GB of its own; the rest is {base}'s)")


def convert(src: Path, out: Path, attention_bits: int = 8, head_bits: int = 8, tail: str = "nvfp4",
            shard_bytes: float = 5e9, log=print, draft: bool = True, repo: str = REPO, link: bool = False):
    """The build of the release in ``src``, written to ``out``. With ``link`` the experts the build keeps as released
    (NVFP4: layers 0 to 19) are not written again: the build links the release's weight file (``LINK``), the model
    takes them from it under the release's names (inkling2_loop.Model.sanitize), and the build's config says how
    many of that file's bytes it uses (``release_weights``: defaults.weights_gb counts those, not the file)."""
    from .models import inkling2_loop as ink

    t0 = time.time()
    out.mkdir(parents=True, exist_ok=True)
    if (out / LINK).is_symlink():  # (a build made again: its own tensors first, the link last, as the first time)
        (out / LINK).unlink()
    config = json.loads((src / "config.json").read_text())
    model = ink.Model(ink.ModelArgs.from_dict(config))
    weights = model.sanitize(mx.load(str(src / WEIGHTS)))  # (lazy: a tensor is read when it is converted)
    names = sorted(weights, key=lambda k: (int(k.split(".layers.")[1].split(".")[0]) if ".layers." in k else -1, k))

    quant, shard, shards, size, index, linked = {}, {}, [], 0, {}, 0

    def flush():
        nonlocal shard, size
        if shard:
            shards.append(shard)
            name = f"model-{len(shards):05d}.safetensors"
            mx.save_safetensors(str(out / name), shard, metadata={"format": "mlx"})
            index.update({k: name for k in shard})
            log(f"wrote {name}: {size / 1e9:.2f} GB ({time.time() - t0:.0f} s)")
            shard, size = {}, 0
            shards[-1] = None
            mx.clear_cache()

    def put(k, v):
        nonlocal size
        mx.eval(v)
        shard[k] = v
        size += v.nbytes

    done = set()
    for k in names:
        if k in done:
            continue
        v = weights[k]
        if ".mlp.experts." in k:
            base = k.rsplit(".", 1)[0]
            w, s = weights[base + ".weight"], weights[base + ".scales"]
            done.update({base + ".weight", base + ".scales", base + ".global_scale"})
            if base + ".global_scale" in weights and link:  # NVFP4: as released, and left in the release's file
                linked += w.nbytes + s.nbytes
            elif base + ".global_scale" in weights:  # NVFP4: as released
                put(base + ".weight", w), put(base + ".scales", s), put(base + ".global_scale", weights[base + ".global_scale"])
            elif tail == "mxfp8":
                put(base + ".weight", w), put(base + ".scales", s)
            else:
                log(f"{base}:")
                w, s, g = tail_nvfp4(w, s, log)
                put(base + ".weight", w), put(base + ".scales", s), put(base + ".global_scale", g)
        elif k.endswith(ATTENTION) or k in HEAD:
            bits = head_bits if k in HEAD else attention_bits
            if bits >= 16:
                put(k, v)
            else:
                path = k[: -len(".weight")]
                wq, s, b = mx.quantize(v, group_size=GS, bits=bits)
                put(path + ".weight", wq), put(path + ".scales", s), put(path + ".biases", b)
                quant[path] = {"group_size": GS, "bits": bits}
        else:
            put(k, v)
        if size >= shard_bytes:
            flush()
    flush()

    n = len(shards)
    weight_map = {}
    for i in range(n):  # the shards' names with their count, as mlx-lm writes them
        old, new = f"model-{i + 1:05d}.safetensors", f"model-{i + 1:05d}-of-{n:05d}.safetensors"
        (out / old).rename(out / new)
        weight_map.update({k: new for k, f in index.items() if f == old})
    total = sum((out / f).stat().st_size for f in set(weight_map.values()))
    (out / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total}, "weight_map": dict(sorted(weight_map.items()))}, indent=2))

    config.pop("vision_config", None)  # text only
    draft_config = config.pop("mtp_config", None)
    if draft and draft_config and (src / DRAFT).exists():
        add_draft(src, out, config, draft_config, log)
    bits = sorted({q["bits"] for q in quant.values()})
    common = max(bits, key=lambda b: sum(q["bits"] == b for q in quant.values())) if bits else 8
    config["quantization"] = {"group_size": GS, "bits": common, "mode": "affine",
                              **{p: q for p, q in sorted(quant.items()) if q["bits"] != common}}
    config["quantization_config"] = config["quantization"]
    if linked:
        (out / LINK).symlink_to((src / WEIGHTS).resolve())
        config["release_weights"] = {"file": LINK, "bytes": linked}
        total += linked
        log(f"linked {LINK} -> {(src / WEIGHTS).resolve()}: {linked / 1e9:.2f} GB of experts stay there")
    for f in SMALL[1:]:
        if (src / f).exists():
            shutil.copy(src / f, out / f)
    name = repo.split("/")[-1].replace("-", " ")
    (out / "README.md").write_text(
        f"# {name}, MLX, NVFP4 experts\n\nConverted from https://huggingface.co/{repo} with Locals "
        "(`python -m locals.convert_inkling`). Text only: the vision tower is left out.\n\n"
        "- Routed experts of layers 0 to 19: NVFP4 with a scale per expert, as released, bit for bit"
        + (f" (in the release's own file, linked as {LINK}: the release's folder has to stay).\n" if linked else ".\n")
        + ("- Routed experts of layers 20 to 23: MXFP8, as released.\n" if tail == "mxfp8" else
           "- Routed experts of layers 20 to 23 (MXFP8 in the release): NVFP4, each block's scale the one that loses least.\n")
        + f"- Attention's projections: {attention_bits}-bit affine, groups of 64. The embedding and the output layer: "
        f"{head_bits}-bit.\n- Everything else as released.\n\nApache-2.0, as the release.\n")
    (out / "config.json").write_text(json.dumps(config, indent=2))  # (last: a build with its config is whole)
    log(f"done: {total / 1e9:.2f} GB" + (f" ({(total - linked) / 1e9:.2f} GB of its own)" if linked else "")
        + f" in {out} ({time.time() - t0:.0f} s)")
    return total


def room(src: Path, out: Path, repo: str, link: bool) -> "str | None":
    """Why the base model's build cannot be made on this disk (what is still to download and to write is more than
    is free, with 2 GB to spare), or None."""
    need = (0 if (src / WEIGHTS).exists() else 19.6e9) + (4.2e9 if link else 15.7e9)
    at = next(p for p in (out, *out.parents) if p.exists())
    free = shutil.disk_usage(at).free
    if free >= need + 2e9:
        return None
    return (f"{repo}'s build needs {need / 1e9:.0f} GB of disk ("
            + ("" if (src / WEIGHTS).exists() else "a 19.5 GB download and ")
            + (f"4.1 GB of its own beside the release, which stays" if link else "a 15.6 GB build")
            + f"); {at} has {free / 1e9:.0f} GB free."
            + ("" if link else " With --link the build leaves the experts of layers 0 to 19 in the release's file: "
                               "4.1 GB instead of 15.6, and the release's folder has to stay."))


def main(argv=None):
    import argparse

    ap = argparse.ArgumentParser(prog="python -m locals.convert_inkling", description=__doc__.split("\n\n")[0])
    ap.add_argument("--repo", default=REPO, help=f"the release on Hugging Face: {REPO} (the default) or {BASE_REPO}")
    ap.add_argument("--src", help="the release's folder (default ~/models/ and the release's name; downloaded if missing)")
    ap.add_argument("--out", help="the build's folder (default the release's with -MLX-nvfp4; with --adapter a new "
                                  "folder, which it needs)")
    ap.add_argument("--link", action="store_true", help="leave the experts of layers 0 to 19 in the release's file, "
                    "linked: 4.1 GB instead of 15.6, and the release's folder has to stay")
    ap.add_argument("--attention-bits", type=int, default=8, choices=(4, 5, 6, 8, 16), help="16: as released (bfloat16)")
    ap.add_argument("--head-bits", type=int, default=8, choices=(4, 5, 6, 8, 16))
    ap.add_argument("--tail", default="nvfp4", choices=("nvfp4", "mxfp8"), help="the experts of layers 20 to 23")
    ap.add_argument("--no-draft", action="store_true", help="leave the draft model (0.64 GB) out of the build")
    ap.add_argument("--draft-only", action="store_true", help="add the draft model to a build already made")
    ap.add_argument("--adapter", help="a direction adapter (GGUF LoRA): makes --out from the build in --base, without that direction")
    ap.add_argument("--base", default="~/models/Inkling-2-Mini-MLX-nvfp4", help="with --adapter: the build it is applied to")
    args = ap.parse_args(argv)
    if args.adapter and not args.out:
        ap.error("--adapter makes a new build: give its folder with --out (the base build stays as it is)")
    name = args.repo.rstrip("/").split("/")[-1]
    src = Path(args.src or f"~/models/{name}").expanduser()
    out = Path(args.out or f"~/models/{name}-MLX-nvfp4").expanduser()
    if args.adapter:
        add_adapter(Path(args.base).expanduser(), Path(args.adapter).expanduser(), out)
        return
    if args.draft_only and args.repo != REPO:
        ap.error(f"{args.repo} has no draft model (Inkling 2 Mini's release has one)")
    if args.repo != REPO:  # (the base model's build, which a first use makes unasked; Inkling 2 Mini's as before)
        why = room(src, out, args.repo, args.link)
        if why:
            raise SystemExit(f"locals: {why}")
    # only what the release's folder lacks: a folder downloaded for a build without the draft model has no
    # mtp.safetensors, and --draft-only needs its 0.64 GB alone, not the 19.5 GB of weights again
    # (the base model's release has no draft model: nothing of it is asked for)
    drafts = args.repo == REPO
    want = [DRAFT] if args.draft_only else [WEIGHTS] + ([DRAFT] if drafts and not args.no_draft else [])
    missing = [f for f in want if not (src / f).exists()]
    if missing or not (src / "config.json").exists():
        from huggingface_hub import snapshot_download

        snapshot_download(args.repo, local_dir=str(src), allow_patterns=SMALL + missing)
    if args.draft_only:
        config = json.loads((out / "config.json").read_text())
        add_draft(src, out, config, json.loads((src / "config.json").read_text())["mtp_config"])
        for key in ("quantization", "quantization_config"):  # (mlx-lm writes both)
            config[key] = config["quantization"]
        (out / "config.json").write_text(json.dumps(config, indent=2))
        return
    convert(src, out, args.attention_bits, args.head_bits, args.tail, draft=not args.no_draft, repo=args.repo, link=args.link)


if __name__ == "__main__":
    main()
