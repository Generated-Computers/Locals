"""Make Qwen3.8-Flash-Next's build for a Mac with memory to hold it: download the FP8 release one file at a time,
quantize it, delete it.

    python -m locals.convert_qwen38 [--out ~/models/Qwen3.8-Flash-Next-MLX-8bit] [--expert-bits 8] [--bits 8]

The release (Qwen/Qwen3.8-Flash-Next-FP8) is 185.5 GB in 131 files: a 125B language model of the architecture
Qwen4-35B-A3B has (locals/models/qwen4_moe.py; ``qwen4_exp`` in its config), a 51B table of n-gram embeddings, a 4B
head that drafts tokens (``mtp.``) and a vision tower. Its experts and its n-gram table are 8-bit floats (FP8 E4M3):
an expert's weight is its bytes' values times a scale for each block of 128 x 128 (``weight_scale_inv``), the table's
its bytes' values times one scale (``weight_scale``). Everything else is bfloat16. Each file is downloaded,
converted, saved and deleted, so the disk holds the build and at most three of the release's files at once.
Resumable: a file whose output is done is skipped. A file takes an M4 Pro 2 to 4 s to convert (three of the release's
own, 4.4 GB, in 10 s), so the download is the time: 40 s a file on the line it was tried on, an hour and a half for
the 131.

The build:

* the linear layers in MLX's affine groups of 64, as Qwen4-35B-A3B's build with the bits a choice: the routed
  experts and the shared ones ``--expert-bits`` (4: 69 GB of the build's 73; 8, the release's own width: 131 GB);
  every other large linear layer (the gated delta layers' and attention's projections, 2.7B parameters) ``--bits``
  (1.5 GB at 4, 2.9 at 8); the embedding, the output layer, the routers, the shared experts' gates, the GDN a/b
  projections, the hyper-connections' mixers, the n-gram layer's projections and the indexers 8-bit always. The
  release stores an expert a tensor (512 a layer, a projection's in one file): here a layer's are stacked as
  ``switch_mlp.gate_proj``, ``up_proj`` and ``down_proj``. A conv1d is moved to MLX's (C, K, 1). Norms are as stored
  (the model adds their 1).
* the n-gram table as the release has it, byte for byte: 320,001,536 rows of 160 in one file (``ngram.f8``, 51.2
  GB), read 16 rows a token on the CPU (on a Mac with four times its size in memory the model reads it into the
  file cache when it loads).
* the drafting head in files of its own (``model-mtp-*.safetensors``), the same recipe.
* no vision tower: text only.

Which bits. Measured on a whole layer of the release's own weights (layer 1's gated delta half and layer 0's experts
half, the modules' outputs beside the same modules with the release's weights, on random inputs, which is the
hardest case for a quantized weight): at 4 bits the gated delta layer's output differs by 20% and the experts' by
15%; at 8 bits by 1.6% and 6% (the 6% is the router picking another tenth expert for 3 tokens in 100, not the
experts' weights, which differ by 0.8%). 4 bits is what Qwen4-35B-A3B's build has (3 for two of its experts'
three projections) and it writes right answers; 8 is the release as nearly as this format holds it. A step of the
stand-in on an M4 Pro's GPU: 26.8 ms with both at 4, 30.8 with the experts at 8, 36.5 with both at 8; less apart
where the GPU is not the limit. So the default on a Mac with 256 GB of memory or more is 8 for both (the model as
released, 136 GB of weights), and 4 for both on others (73 GB); ``--expert-bits 4 --bits 4`` on a large Mac makes
the fastest build.

The build's config says ``qwen4_moe``, the model type Locals runs it as.
"""

import json
import os
import queue
import re
import shutil
import threading
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from . import convert_qwen4 as base
from .models.qwen4_moe import e4m3_values

REPO = "Qwen/Qwen3.8-Flash-Next-FP8"
REV = "7fb48d708ca6cd8eeed8f4db0433be18af96984f"
GS = 64
BLOCK = 128  # the release's "fine-grained FP8": a scale a block of 128 x 128
SMALL = ["config.json", "generation_config.json", "model.safetensors.index.json", "LICENSE", "tokenizer.json",
         "tokenizer_config.json", "chat_template.jinja", "vocab.json", "merges.txt"]
NGRAM = base.NGRAM
NGRAM_SCALE = ".ple.ple_embedding.ngram_embedding.weight_scale"
EXPERT = re.compile(r"^(.*\.mlp\.)experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.(weight|weight_scale_inv)$")
BATCH = 32  # experts decoded and quantized at once (a 640 x 2,560 expert: 6.6 MB of float32 each)
DTYPES = {"BF16": (np.uint16, mx.bfloat16), "F16": (np.float16, None), "F32": (np.float32, None), "I64": (np.int64, None),
          "I32": (np.int32, None), "F8_E4M3": (np.uint8, None)}


def header(path) -> tuple:
    """(where a safetensors file's data starts, its tensors: name -> dtype, shape, data_offsets)."""
    with open(path, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        tensors = json.loads(f.read(n))
    tensors.pop("__metadata__", None)
    return 8 + n, tensors


def raw(path, start: int, info: dict) -> np.ndarray:
    """A tensor's values as the file has them (a mapping, not a copy): 8-bit floats as their bytes, bfloat16 as
    uint16."""
    lo, hi = info["data_offsets"]
    kind = DTYPES[info["dtype"]][0]
    a = np.memmap(path, dtype=np.uint8, mode="r", offset=start + lo, shape=(hi - lo,)) if hi > lo else np.zeros(0, np.uint8)
    return a.view(kind).reshape(info["shape"])


def tensor(path, start: int, info: dict) -> mx.array:
    a = mx.array(raw(path, start, info))
    view = DTYPES[info["dtype"]][1]
    return a.view(view) if view is not None else a


_VALUES = None


def decode(codes: mx.array, scale: mx.array) -> mx.array:
    """Experts' weights (n, out, in) float32 from their bytes and their scales (n, out / 128, in / 128)."""
    global _VALUES
    if _VALUES is None:
        _VALUES = mx.array(e4m3_values())
    out, inn = codes.shape[-2:]
    s = mx.repeat(mx.repeat(scale.astype(mx.float32), BLOCK, axis=-2), BLOCK, axis=-1)[..., :out, :inn]
    return _VALUES[codes.astype(mx.uint32)] * s


class Hub:
    """The release on the hub: a file is downloaded when asked for and deleted once converted."""

    def __init__(self, staging, repo=REPO, rev=REV):
        self.staging, self.repo, self.rev = str(staging), repo, rev

    def fetch(self, fname: str) -> str:
        return base.fetch(fname, self.staging, self.repo, self.rev)

    def done(self, path: str) -> None:
        os.remove(path)

    def name(self) -> str:
        return f"https://huggingface.co/{self.repo} (revision {self.rev})"


class Folder:
    """The release already in a folder (``--source``): read where it is, nothing deleted."""

    def __init__(self, folder):
        self.folder = Path(folder)

    def fetch(self, fname: str) -> str:
        return str(self.folder / fname)

    def done(self, path: str) -> None:
        pass

    def name(self) -> str:
        return str(self.folder)


class Experts:
    """The experts met so far whose layer is not whole yet: each quantized as it comes (name, expert -> its three
    arrays), and a weight whose scale has not come (or the other way), kept as it was read. ``carry`` is what a
    later file needs of this one's, saved beside the outputs so a conversion stopped between two files resumes."""

    def __init__(self, count: int, bits: int):
        self.count, self.bits = count, bits
        self.parts: dict = {}  # (prefix, projection) -> {expert: (weight, scales, biases)}
        self.loose: dict = {}  # a tensor's name -> its array, until its other half comes

    def add(self, found: dict, out: dict, quant: dict, log) -> None:
        """``found``: this file's expert tensors by name. Whole layers go to ``out`` under the build's names."""
        found = {**self.loose, **found}
        self.loose = {}
        ready: dict = {}
        for name in sorted(found):
            m = EXPERT.match(name)
            if m.group(4) != "weight":
                continue
            scale = found.get(name + "_scale_inv")
            if scale is None:
                self.loose[name] = found[name]
            else:
                ready.setdefault((m.group(1), m.group(3)), []).append((int(m.group(2)), found[name], scale))
        for name in found:
            if name.endswith("_scale_inv") and name[: -len("_scale_inv")] not in found:
                self.loose[name] = found[name]
        for key, items in ready.items():
            have = self.parts.setdefault(key, {})
            for lo in range(0, len(items), BATCH):
                batch = items[lo : lo + BATCH]
                w = decode(mx.stack([c for _, c, _ in batch]), mx.stack([s for _, _, s in batch]))
                wb = w.astype(mx.bfloat16)
                wq, s, b = mx.quantize(wb, group_size=GS, bits=self.bits)
                back = mx.dequantize(wq, s, b, group_size=GS, bits=self.bits).astype(mx.float32)
                err = mx.sqrt(mx.sum(mx.square(back - w)) / mx.maximum(mx.sum(mx.square(w)), 1e-30))
                rms = mx.sqrt(mx.mean(mx.square(w)))
                mx.eval(wq, s, b, err, rms)
                if not 1e-5 < float(rms) < 10:  # (bytes times scale: a scale used the other way round gives millions)
                    raise RuntimeError(f"{key[0]}experts {batch[0][0]}..: decoded weights have RMS {float(rms):.3g}; "
                                       "the release's format is not the one this converter reads")
                for i, (e, _, _) in enumerate(batch):
                    have[e] = (wq[i], s[i], b[i])
                log.write(f"{key[0]}experts.{batch[0][0]}-{batch[-1][0]}.{key[1]} bits={self.bits} rms={float(rms):.5f} "
                          f"rel_err={float(err):.5f}\n")
                del w, wb, back
            if len(have) == self.count:
                prefix = key[0] + "switch_mlp." + key[1]
                for at, part in enumerate((".weight", ".scales", ".biases")):
                    out[prefix + part] = mx.stack([have[e][at] for e in range(self.count)])
                mx.eval(out[prefix + ".weight"], out[prefix + ".scales"], out[prefix + ".biases"])
                quant[prefix] = {"group_size": GS, "bits": self.bits}
                del self.parts[key]

    def carry(self) -> dict:
        out = {"loose|" + k: v for k, v in self.loose.items()}
        for (prefix, proj), have in self.parts.items():
            for e, arrays in have.items():
                for at, a in enumerate(arrays):
                    out[f"part|{prefix}|{proj}|{e}|{at}"] = a
        return out

    def resume(self, saved: dict) -> None:
        for k, v in saved.items():
            kind, rest = k.split("|", 1)
            if kind == "loose":
                self.loose[rest] = v
            else:
                prefix, proj, e, at = rest.split("|")
                slot = self.parts.setdefault((prefix, proj), {}).setdefault(int(e), [None, None, None])
                slot[int(at)] = v


def ngram_part(outdir: Path, part: int, parts: int, a: np.ndarray, log) -> tuple:
    """One of the table's parts into its place in ``ngram.f8``, its bytes as they are. (rows a part, a row's width)."""
    if a.dtype != np.uint8:
        raise RuntimeError("the n-gram table is not 8-bit floats: not the release this converter reads")
    rows, dim = a.shape
    path, size = outdir / "ngram.f8", rows * parts * dim
    if not path.exists() or path.stat().st_size != size:
        with open(path, "wb") as f:
            f.truncate(size)
    table = np.memmap(path, dtype=np.uint8, mode="r+", shape=(rows * parts, dim))
    table[part * rows : (part + 1) * rows] = a
    table.flush()
    del table
    bad = int(np.count_nonzero((a & 0x7F) == 0x7F))  # (the two bytes that are not numbers: a row with one would be)
    if bad:
        print(f"warning: part {part} of the n-gram table has {bad} bytes that are not numbers", flush=True)
    log.write(f"ngram part {part} rows={rows} dim={dim} as stored; not numbers: {bad}\n")
    return rows, dim


def convert_file(path, outdir: Path, experts: Experts, draft: Experts, bits: int, parts: int, log) -> tuple:
    """A file of the release: (the build's tensors, their quantization, what it says of the n-gram table)."""
    start, tensors = header(path)
    out, quant, table = {}, {}, {}
    found, found_draft = {}, {}
    for name in sorted(tensors):
        info = tensors[name]
        if name.startswith("model.visual."):
            continue
        if EXPERT.match(name):
            (found_draft if name.startswith("mtp.") else found)[name] = tensor(path, start, info)
        elif NGRAM in name:
            rows, dim = ngram_part(outdir, int(name.split(NGRAM)[1].split(".")[0]), parts, raw(path, start, info), log)
            table.update(rows=rows * parts, dim=dim)
        elif name.endswith(NGRAM_SCALE):
            table["scale"] = float(tensor(path, start, info).astype(mx.float32).reshape(-1)[0])
        elif info["dtype"] == "F8_E4M3":
            raise RuntimeError(f"{name}: an 8-bit float tensor this converter does not know")
        else:
            a = tensor(path, start, info)
            if name.endswith("conv1d.weight"):
                out[name] = a.moveaxis(2, 1) if a.shape[-1] != 1 else a  # HF (C, 1, K) -> MLX (C, K, 1)
            elif a.ndim == 2 and name.endswith(".weight"):  # every linear layer and the embedding
                # (the shared expert at the routed experts' bits: it is then a slot of their kernels, qwen4_fast.FusedMoe)
                width = 8 if name.endswith(base.EIGHT_BIT) else (experts.bits if ".mlp.shared_expert." in name else bits)
                base.quantize(name[: -len(".weight")], a, width, out, quant, log)
            else:
                out[name] = a
            mx.eval(*out.values())
    experts.add(found, out, quant, log)
    draft.add(found_draft, out, quant, log)
    return out, quant, table


def convert_all(source, outdir, expert_bits: int = 4, bits: int = 4):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    meta = outdir / "_convert"
    meta.mkdir(exist_ok=True)
    for f in SMALL:
        if not (meta / Path(f).name).exists():
            shutil.copy(source.fetch(f), meta / Path(f).name)
    cfg = json.loads((meta / "config.json").read_text())
    text = cfg.get("text_config", cfg)
    recipe = {"expert_bits": expert_bits, "bits": bits}
    if (meta / "recipe.json").exists() and json.loads((meta / "recipe.json").read_text()) != recipe:
        raise SystemExit(f"{outdir} holds a conversion with other bits ({(meta / 'recipe.json').read_text()}): "
                         "give another --out or delete it")
    (meta / "recipe.json").write_text(json.dumps(recipe))
    index = json.loads((meta / "model.safetensors.index.json").read_text())["weight_map"]
    files = sorted(set(index.values()))
    n = len(files)
    outname = {f: f"model-{i + 1:05d}-of-{n:05d}.safetensors" for i, f in enumerate(files)}
    done = [f for f in files if (meta / (outname[f] + ".done")).exists()]
    if done != files[: len(done)]:
        raise SystemExit(f"{meta}: files done out of order; delete the folder and start again")
    todo = files[len(done):]
    print(f"{len(files)} files, {len(todo)} to do", flush=True)

    experts, draft = Experts(int(text["num_experts"]), expert_bits), Experts(int(text["num_experts"]), expert_bits)
    if done:
        saved = meta / (outname[done[-1]] + ".carry.safetensors")
        if saved.exists():
            carried = mx.load(str(saved))
            experts.resume({k[len("main|"):]: v for k, v in carried.items() if k.startswith("main|")})
            draft.resume({k[len("mtp|"):]: v for k, v in carried.items() if k.startswith("mtp|")})

    q: "queue.Queue" = queue.Queue(maxsize=1)

    def downloader():
        try:
            for f in todo:
                t = time.time()
                p = source.fetch(f)
                size = os.path.getsize(p)
                print(f"got {f} {size / 1e9:.2f} GB in {time.time() - t:.0f} s", flush=True)
                q.put((f, p))
            q.put(None)
        except BaseException as e:  # noqa: BLE001  # (the main thread says it and stops)
            q.put(e)

    threading.Thread(target=downloader, daemon=True).start()
    parts = int(text.get("split_ngram_parts", 128))
    with open(meta / "quant_log.txt", "a") as log:
        last = done[-1] if done else None
        while (item := q.get()) is not None:
            if isinstance(item, BaseException):
                raise item
            f, p = item
            t = time.time()
            out, quant, table = convert_file(p, outdir, experts, draft, bits, parts, log)
            log.flush()
            main_part = {k: v for k, v in out.items() if not k.startswith("mtp.")}
            head = {k: v for k, v in out.items() if k.startswith("mtp.")}
            keys = {}
            if main_part:
                mx.save_safetensors(str(outdir / outname[f]), main_part, metadata={"format": "mlx"})
                keys.update({k: outname[f] for k in main_part})
            if head:
                dname = outname[f].replace("model-", "model-mtp-")
                mx.save_safetensors(str(outdir / dname), head, metadata={"format": "mlx"})
                keys.update({k: dname for k in head})
            carried = {**{"main|" + k: v for k, v in experts.carry().items()}, **{"mtp|" + k: v for k, v in draft.carry().items()}}
            if carried:
                mx.save_safetensors(str(meta / (outname[f] + ".carry.safetensors")), carried)
            (meta / (outname[f] + ".quant.json")).write_text(json.dumps(quant))
            (meta / (outname[f] + ".keys.json")).write_text(json.dumps(keys))
            if table:
                known = json.loads((meta / "ngram.json").read_text()) if (meta / "ngram.json").exists() else {}
                (meta / "ngram.json").write_text(json.dumps({**known, **table}))
            (meta / (outname[f] + ".done")).write_text("")
            if last is not None and (meta / (outname[last] + ".carry.safetensors")).exists():
                os.remove(meta / (outname[last] + ".carry.safetensors"))
            last = f
            del out, main_part, head, carried
            source.done(p)
            mx.clear_cache()
            print(f"converted {f} -> {outname[f]} in {time.time() - t:.0f} s; free disk "
                  f"{shutil.disk_usage(str(outdir)).free / 1e9:.1f} GB", flush=True)

    if experts.parts or experts.loose or draft.parts or draft.loose:
        left = sorted({k[0] for k in list(experts.parts) + list(draft.parts)}) + sorted(experts.loose)[:3] + sorted(draft.loose)[:3]
        raise RuntimeError(f"the release ended with experts missing: {left[:6]}")
    quant, weight_map = {}, {}
    for f in files:
        quant.update(json.loads((meta / (outname[f] + ".quant.json")).read_text()))
        weight_map.update(json.loads((meta / (outname[f] + ".keys.json")).read_text()))
    # (a projection's experts are stacked when its 512th comes, each projection by itself: a layer with one of its
    # three never met would end here without a word)
    stacked = {k[: -len(".weight")] for k in weight_map if ".switch_mlp." in k and k.endswith(".weight")}
    want = {f"model.language_model.layers.{i}.mlp.switch_mlp.{p}" for i in range(int(text["num_hidden_layers"]))
            for p in ("gate_proj", "up_proj", "down_proj")}
    if any(k.startswith("mtp.") for k in weight_map):
        want |= {f"mtp.layers.{i}.mlp.switch_mlp.{p}" for i in range(int((text.get("mtp") or {}).get("num_hidden_layers", 1)))
                 for p in ("gate_proj", "up_proj", "down_proj")}
    if stacked != want:
        raise RuntimeError(f"the release's experts are not the model's: missing {sorted(want - stacked)[:4]}, "
                           f"not expected {sorted(stacked - want)[:4]}")
    table = json.loads((meta / "ngram.json").read_text())
    if not {"rows", "dim", "scale"} <= set(table):
        raise RuntimeError(f"the release's n-gram table is incomplete: {table}")
    for k in ("auto_map", "vision_config", "quantization_config"):  # (the release's FP8 settings are not the build's)
        cfg.pop(k, None)
    cfg["release"] = {"repo": getattr(source, "repo", None), "revision": getattr(source, "rev", None),
                      "model_type": cfg.get("model_type")}
    cfg["model_type"] = "qwen4_moe"  # (what Locals runs it as: locals/models/qwen4_moe.py)

    # (mlx-lm asks for a layer's bits by its path in the MLX model: locals/models/qwen4_moe.py's names)
    def path(k):
        if k.startswith("model.language_model."):
            return "language_model.model." + k[len("model.language_model."):]
        return "language_model." + k if k.startswith("lm_head") else k

    qcfg = {"group_size": GS, "bits": bits, "mode": "affine",
            **{path(k): v for k, v in sorted(quant.items()) if v["bits"] != bits and not k.startswith("mtp.")}}
    cfg["quantization"] = qcfg
    cfg["quantization_config"] = qcfg
    cfg["mtp_quantization"] = {k: v for k, v in sorted(quant.items()) if k.startswith("mtp.")}
    cfg["ngram_table"] = {"file": "ngram.f8", "format": "e4m3", "scale": table["scale"], "rows": table["rows"], "dim": table["dim"]}
    (outdir / "config.json").write_text(json.dumps(cfg, indent=2))
    total = sum((outdir / o).stat().st_size for o in set(weight_map.values()))
    (outdir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total}, "weight_map": dict(sorted(weight_map.items()))}, indent=2))
    for f in SMALL:
        name = Path(f).name
        if name not in ("config.json", "model.safetensors.index.json"):
            shutil.copy(meta / name, outdir / name)
    (outdir / "README.md").write_text(
        f"# Qwen3.8-Flash-Next, MLX, for Locals\n\nConverted from {source.name()} with Locals "
        f"(python -m locals.convert_qwen38 --expert-bits {expert_bits} --bits {bits}).\n\nAffine quantization, group "
        f"size 64: routed experts {expert_bits}-bit; embedding, output layer, routers, shared-expert gates, GDN a/b "
        f"projections, hyper-connection mixers, n-gram projections and indexers 8-bit; every other linear layer "
        f"{bits}-bit. The n-gram table is ngram.f8, the release's 8-bit floats as they are (one scale, in "
        "config.json). The drafting head is in model-mtp-*.safetensors. Text only.\n\nThe model's license is the "
        "release's (see LICENSE).\n")
    print(f"done: {total / 1e9:.2f} GB of weights in {outdir}", flush=True)


def defaults(memory: int, expert_bits=None, bits=None) -> tuple:
    """(the experts' bits, the other large layers') where none is asked for: the release's own 8 for both on a Mac
    with 256 GB of memory or more, 4 for both on others (this module's docstring says what each costs)."""
    wide = 8 if memory >= 250e9 else 4
    return (wide if expert_bits is None else expert_bits), (wide if bits is None else bits)


def folder_name(expert_bits: int, bits: int) -> str:
    return "Qwen3.8-Flash-Next-MLX-" + (f"{bits}bit" if expert_bits == bits else f"mixed-{expert_bits}-{bits}bit")


def main(argv=None):
    import argparse

    ap = argparse.ArgumentParser(prog="python -m locals.convert_qwen38", description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=None, help="the build's folder (default: ~/models/Qwen3.8-Flash-Next-MLX-<bits>bit)")
    ap.add_argument("--expert-bits", type=int, default=None, choices=(3, 4, 5, 6, 8),
                    help="the experts' bits (default: 8, the release's own, on a Mac with 256 GB of memory or more; 4 on others)")
    ap.add_argument("--bits", type=int, default=None, choices=(4, 8),
                    help="the other large layers' bits (default: 8 on a Mac with 256 GB of memory or more; 4 on others)")
    ap.add_argument("--source", default=None, help="a folder that already holds the release (default: download it)")
    ap.add_argument("--staging", default=None, help="where the release's files wait their turn (default: OUT/_download)")
    args = ap.parse_args(argv)
    memory = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    args.expert_bits, args.bits = defaults(memory, args.expert_bits, args.bits)
    out = Path(args.out or f"~/models/{folder_name(args.expert_bits, args.bits)}").expanduser()
    # What the build takes (the real model's: 120.8B expert parameters, 2.5B more in the drafting head, 51.2 GB of table)
    weights = 123.3e9 * (args.expert_bits + 0.5) / 8 + (3.8e9 if args.bits == 4 else 5.2e9)
    need = weights + 51.2e9 + 8e9  # (and three of the release's files at once)
    out.parent.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(str(out.parent)).free
    have = sum(f.stat().st_size for f in out.glob("*") if f.is_file()) if out.exists() else 0
    print(f"experts {args.expert_bits}-bit, other large layers {args.bits}-bit: about {weights / 1e9:.0f} GB of weights and a 51 GB n-gram "
          f"table in {out}; the Mac has {memory / 1e9:.0f} GB of memory, the disk {free / 1e9:.0f} GB free", flush=True)
    if not args.source and free + have < need:
        raise SystemExit(f"not enough disk: the build needs about {need / 1e9:.0f} GB free here ({free / 1e9:.0f} GB are); "
                         "give another --out, or fewer --expert-bits")
    if weights > 0.8 * memory:
        print(f"note: {weights / 1e9:.0f} GB of weights will not fit this Mac's {memory / 1e9:.0f} GB of memory with room to run", flush=True)
    source = Folder(Path(args.source).expanduser()) if args.source else Hub(Path(args.staging).expanduser() if args.staging else out / "_download")
    convert_all(source, out, args.expert_bits, args.bits)


if __name__ == "__main__":
    main()
