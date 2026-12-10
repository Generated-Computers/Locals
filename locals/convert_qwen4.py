"""Make Qwen4-35B-A3B's build for a 24 GB Mac: download the bf16 release one file at a time, quantize it, delete it.

    python -m locals.convert_qwen4 [--out ~/models/Qwen4-35B-A3B-MLX-mixed-3-4bit]

The release (Qwen/Qwen4-35B-A3B) is 113.6 GB in 33 files: a 35B language model, a 20B table of n-gram embeddings,
a 2B head that drafts tokens (``mtp.``) and a vision tower. Each file is downloaded, converted, saved and deleted,
so the disk holds the build and at most three of the release's files at once. Resumable: a file whose output is
done is skipped.

The build:

* the language model's linear layers in MLX's affine groups of 64, as Clover's build (the same layers, measured
  there): routed experts 3-bit, their down projection 4-bit in the 20 layers mlx-lm's mixed_3_4 recipe gives more
  bits; the embedding, the output layer, the routers, the shared experts' gates, the GDN a/b projections and what
  is new in Qwen4 and small (the hyper-connections' mixers, the n-gram layer's projections, the indexers) 8-bit;
  every other linear layer 4-bit. The fused gate/up of the experts is split into ``switch_mlp.gate_proj`` and
  ``up_proj``, a conv1d moved to MLX's (C, K, 1). Norms are as stored (the model adds their 1).
* the n-gram table not in the weights at all: 160,003,584 rows of 128, read 16 rows a token, so it stays on the
  SSD as one file of int8 rows (``ngram.i8``, 20.5 GB) with a scale a row (``ngram.scale.f16``), which the model
  maps into memory and reads on the CPU.
* the drafting head in files of its own (``model-mtp-*.safetensors``), the same recipe.
* no vision tower: text only.
"""

import json
import os
import queue
import shutil
import threading
import time
from pathlib import Path

os.environ.setdefault("HF_XET_CHUNK_CACHE_SIZE_BYTES", "0")  # no second copy of what is downloaded
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import mlx.core as mx
import numpy as np
from huggingface_hub import hf_hub_download

REPO = "Qwen/Qwen4-35B-A3B"
REV = "849378c8db0d4537b7c6731738147378729d8920"
GS = 64
LAYERS = 40
SMALL = ["config.json", "generation_config.json", "model.safetensors.index.json", "LICENSE", "tokenizer-compat/tokenizer.json",
         "tokenizer-compat/tokenizer_config.json", "tokenizer-compat/chat_template.jinja", "tokenizer-compat/vocab.json",
         "tokenizer-compat/merges.txt"]
EIGHT_BIT = ("embed_tokens.weight", "lm_head.weight", ".mlp.gate.weight", ".shared_expert_gate.weight", ".in_proj_a.weight",
             ".in_proj_b.weight", ".input_mix_weight_down.weight", ".input_mix_weight_up.weight", ".block_inject_weight.weight",
             ".ple.key_proj.weight", ".ple.value_proj.weight", ".index_qk_proj.weight", "mtp.fc_embedding.weight",
             "mtp.fc_hidden.weight")
NGRAM = ".ple.ple_embedding.ngram_embedding.shard_"
NGRAM_ROWS, NGRAM_PARTS, NGRAM_DIM = 1250028, 128, 128


def more_bits(i: int) -> bool:  # mlx-lm's mixed_3_4 choice of layers
    return i < LAYERS // 8 or i >= 7 * LAYERS // 8 or (i - LAYERS // 8) % 3 == 2


def layer_of(name: str) -> int:
    return int(name.split(".layers.")[1].split(".")[0])


def quantize(prefix, w, bits, out, quant, log):
    wq, s, b = mx.quantize(w, group_size=GS, bits=bits)
    mx.eval(wq, s, b)
    back = mx.dequantize(wq, s, b, group_size=GS, bits=bits)
    wf = w.astype(mx.float32)
    err = mx.sqrt(mx.sum(mx.square(back.astype(mx.float32) - wf)) / mx.maximum(mx.sum(mx.square(wf)), 1e-30))
    out[prefix + ".weight"], out[prefix + ".scales"], out[prefix + ".biases"] = wq, s, b
    quant[prefix] = {"group_size": GS, "bits": bits}
    log.write(f"{prefix} bits={bits} shape={tuple(w.shape)} rel_err={float(err):.5f}\n")


def ngram_rows(outdir: Path, part: int, a: mx.array, log) -> None:
    """One of the table's 128 parts into its place in ``ngram.i8``: each row as int8 with its own scale (the
    largest magnitude over 127), which is ``ngram.scale.f16``'s."""
    total = NGRAM_ROWS * NGRAM_PARTS
    paths = outdir / "ngram.i8", outdir / "ngram.scale.f16"
    for p, size in zip(paths, (total * NGRAM_DIM, total * 2)):
        if not p.exists() or p.stat().st_size != size:
            with open(p, "wb") as f:
                f.truncate(size)
    rows = np.array(a.astype(mx.float32))
    assert rows.shape == (NGRAM_ROWS, NGRAM_DIM), rows.shape
    scale = (np.abs(rows).max(axis=1) / 127.0).astype(np.float16)
    safe = np.where(scale > 0, scale, 1).astype(np.float32)
    q = np.clip(np.rint(rows / safe[:, None]), -127, 127).astype(np.int8)
    err = float(np.sqrt(((q * safe[:, None] - rows) ** 2).sum() / max(float((rows ** 2).sum()), 1e-30)))
    table = np.memmap(paths[0], dtype=np.int8, mode="r+", shape=(total, NGRAM_DIM))
    scales = np.memmap(paths[1], dtype=np.float16, mode="r+", shape=(total,))
    table[part * NGRAM_ROWS:(part + 1) * NGRAM_ROWS] = q
    scales[part * NGRAM_ROWS:(part + 1) * NGRAM_ROWS] = scale
    table.flush(), scales.flush()
    del table, scales
    log.write(f"ngram part {part} int8 rel_err={err:.5f}\n")


def convert(name, a, out, quant, log, outdir):
    if name.startswith("model.visual."):
        return
    if NGRAM in name:
        ngram_rows(outdir, int(name.split(NGRAM)[1].split(".")[0]), a, log)
    elif name.endswith(".mlp.experts.gate_up_proj"):
        base = name[: -len("experts.gate_up_proj")] + "switch_mlp."
        mid = a.shape[-2] // 2
        quantize(base + "gate_proj", a[..., :mid, :], 3, out, quant, log)
        quantize(base + "up_proj", a[..., mid:, :], 3, out, quant, log)
    elif name.endswith(".mlp.experts.down_proj"):
        base = name[: -len("experts.down_proj")] + "switch_mlp."
        quantize(base + "down_proj", a, 4 if more_bits(layer_of(name)) else 3, out, quant, log)
    elif name.endswith("conv1d.weight"):
        out[name] = a.moveaxis(2, 1) if a.shape[-1] != 1 else a  # HF (C, 1, K) -> MLX (C, K, 1)
    elif a.ndim == 2 and name.endswith(".weight"):  # every linear layer and the embedding
        quantize(name[: -len(".weight")], a, 8 if name.endswith(EIGHT_BIT) else 4, out, quant, log)
    else:
        out[name] = a


PARTS = 12  # connections a file: one got 9 MB/s where six got 43 (hf_xet stalled on the first file)
CHUNK = 16 << 20
_SHA: dict = {}


def _sizes(repo=None, rev=None) -> dict:
    """(size, sha256) of a release's large files, from the hub (this model's; convert_qwen38.py names its own)."""
    repo, rev = repo or REPO, rev or REV
    if (repo, rev) not in _SHA:
        from huggingface_hub import HfApi

        found = _SHA[(repo, rev)] = {}
        for s in HfApi().model_info(repo, revision=rev, files_metadata=True).siblings:
            if s.lfs is not None:
                found[s.rfilename] = (s.size, s.lfs.sha256 if hasattr(s.lfs, "sha256") else s.lfs["sha256"])
    return _SHA[(repo, rev)]


def fetch(fname, staging, repo=None, rev=None):
    """A file of the release in ``staging``: a small one through the hub's client, a weight file in PARTS ranges at
    once, each resumed where it stopped, and checked against the hub's sha256."""
    import hashlib
    import urllib.request

    from huggingface_hub import hf_hub_url

    repo, rev = repo or REPO, rev or REV
    if not fname.endswith(".safetensors"):
        for attempt in range(8):
            try:
                return hf_hub_download(repo, fname, revision=rev, local_dir=staging)
            except Exception as e:  # network hiccups
                print(f"download {fname} failed ({e!r}); retry {attempt + 1}", flush=True)
                time.sleep(15 * (attempt + 1))
        raise RuntimeError(f"could not download {fname}")
    size, sha = _sizes(repo, rev)[fname]
    path = Path(staging) / fname
    path.parent.mkdir(parents=True, exist_ok=True)
    url = hf_hub_url(repo, fname, revision=rev)
    # Chunks of 16 MB taken from a queue by PARTS connections; one that falls under 0.4 MB/s is dropped and its
    # chunk goes back (connections to the hub's CDN ran from 0.1 to 17 MB/s at once, and with a fixed range each
    # the slowest set the file's time).
    todo: "queue.Queue" = queue.Queue()
    for lo in range(0, size, CHUNK):
        todo.put((lo, min(size, lo + CHUNK)))
    fd = os.open(path, os.O_RDWR | os.O_CREAT)
    os.ftruncate(fd, size)
    errors = [0]

    def worker():
        while True:
            try:
                lo, hi = todo.get_nowait()
            except queue.Empty:
                return
            got = 0
            try:
                req = urllib.request.Request(url, headers={"Range": f"bytes={lo}-{hi - 1}", "User-Agent": "locals-convert"})
                t0 = time.time()
                with urllib.request.urlopen(req, timeout=30) as r:
                    while lo + got < hi:
                        buf = r.read(min(1 << 18, hi - lo - got))
                        if not buf:
                            break
                        os.pwrite(fd, buf, lo + got)
                        got += len(buf)
                        if time.time() - t0 > 8 and got / (time.time() - t0) < 4e5:
                            break  # (a slow connection: the rest of the chunk on another)
            except Exception:  # noqa: BLE001  # a dropped connection
                errors[0] += 1
                time.sleep(min(30, 1 + errors[0] // 8))
            if lo + got < hi:
                todo.put((lo + got, hi))
            if errors[0] > 2000:
                return

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(PARTS)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    os.close(fd)
    if not todo.empty():
        raise RuntimeError(f"could not download {fname}")
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    if h.hexdigest() != sha:
        os.remove(path)
        raise RuntimeError(f"{fname}: sha256 does not match the hub's")
    return str(path)


def convert_all(staging, outdir):
    staging, outdir = Path(staging), Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    meta = outdir / "_convert"
    meta.mkdir(exist_ok=True)
    for f in SMALL:
        if not (meta / Path(f).name).exists():
            shutil.copy(fetch(f, str(staging)), meta / Path(f).name)
    index = json.loads((meta / "model.safetensors.index.json").read_text())["weight_map"]
    files = sorted(set(index.values()))
    n = len(files)
    outname = {f: f"model-{i + 1:05d}-of-{n:05d}.safetensors" for i, f in enumerate(files)}
    todo = [f for f in files if not (meta / (outname[f] + ".done")).exists()]
    print(f"{len(files)} files, {len(todo)} to do", flush=True)

    q: "queue.Queue" = queue.Queue(maxsize=1)

    def downloader():
        for f in todo:
            t = time.time()
            p = fetch(f, str(staging))
            size = os.path.getsize(p)
            print(f"downloaded {f} {size / 1e9:.2f} GB in {time.time() - t:.0f} s ({size / 1e6 / max(time.time() - t, 1e-3):.0f} MB/s)", flush=True)
            q.put((f, p))
        q.put(None)

    threading.Thread(target=downloader, daemon=True).start()
    with open(meta / "quant_log.txt", "a") as log:
        while (item := q.get()) is not None:
            f, p = item
            t = time.time()
            weights = mx.load(p)
            out, quant = {}, {}
            for name in sorted(weights):
                convert(name, weights[name], out, quant, log, outdir)
                mx.eval(*[out[k] for k in out])
            log.flush()
            main_part = {k: v for k, v in out.items() if not k.startswith("mtp.")}
            draft = {k: v for k, v in out.items() if k.startswith("mtp.")}
            keys = {}
            if main_part:
                mx.save_safetensors(str(outdir / outname[f]), main_part, metadata={"format": "mlx"})
                keys.update({k: outname[f] for k in main_part})
            if draft:
                dname = outname[f].replace("model-", "model-mtp-")
                mx.save_safetensors(str(outdir / dname), draft, metadata={"format": "mlx"})
                keys.update({k: dname for k in draft})
            (meta / (outname[f] + ".quant.json")).write_text(json.dumps(quant))
            (meta / (outname[f] + ".keys.json")).write_text(json.dumps(keys))
            (meta / (outname[f] + ".done")).write_text("")
            del weights, out, main_part, draft
            os.remove(p)
            mx.clear_cache()
            print(f"converted {f} -> {outname[f]} in {time.time() - t:.0f} s; free disk "
                  f"{shutil.disk_usage(str(outdir)).free / 1e9:.1f} GB", flush=True)

    quant, weight_map = {}, {}
    for f in files:
        quant.update(json.loads((meta / (outname[f] + ".quant.json")).read_text()))
        weight_map.update(json.loads((meta / (outname[f] + ".keys.json")).read_text()))
    cfg = json.loads((meta / "config.json").read_text())
    cfg.pop("auto_map", None)
    cfg.pop("vision_config", None)
    # (mlx-lm asks for a layer's bits by its path in the MLX model: locals/models/qwen4_moe.py's names)
    def path(k):
        if k.startswith("model.language_model."):
            return "language_model.model." + k[len("model.language_model."):]
        return "language_model." + k if k.startswith("lm_head") else k

    qcfg = {"group_size": GS, "bits": 4, "mode": "affine",
            **{path(k): v for k, v in sorted(quant.items()) if v["bits"] != 4 and not k.startswith("mtp.")}}
    cfg["quantization"] = qcfg
    cfg["quantization_config"] = qcfg
    cfg["mtp_quantization"] = {k: v for k, v in sorted(quant.items()) if k.startswith("mtp.")}
    cfg["ngram_table"] = {"file": "ngram.i8", "scales": "ngram.scale.f16", "rows": NGRAM_ROWS * NGRAM_PARTS, "dim": NGRAM_DIM}
    (outdir / "config.json").write_text(json.dumps(cfg, indent=2))
    total = sum((outdir / o).stat().st_size for o in set(weight_map.values()))
    (outdir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total}, "weight_map": dict(sorted(weight_map.items()))}, indent=2))
    for f in SMALL:
        name = Path(f).name
        if name not in ("config.json", "model.safetensors.index.json"):
            shutil.copy(meta / name, outdir / name)
    (outdir / "README.md").write_text(
        f"# Qwen4-35B-A3B, MLX, mixed 3/4-bit, for Locals\n\nConverted from https://huggingface.co/{REPO} (revision {REV}) "
        "with Locals (python -m locals.convert_qwen4).\n\nAffine quantization, group size 64: routed experts 3-bit, their "
        "down projection 4-bit in layers 0-4, 7, 10, ..., 34 and 35-39; embedding, output layer, routers, shared-expert "
        "gates, GDN a/b projections, hyper-connection mixers, n-gram projections and indexers 8-bit; every other linear "
        "layer 4-bit. The n-gram table is ngram.i8 (int8 rows, a scale a row in ngram.scale.f16), read from the disk. "
        "The drafting head is in model-mtp-*.safetensors. Text only.\n\nThe model is Apache-2.0 (see LICENSE).\n")
    print(f"done: {total / 1e9:.2f} GB of weights in {outdir}", flush=True)


def main(argv=None):
    import argparse

    ap = argparse.ArgumentParser(prog="python -m locals.convert_qwen4", description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default="~/models/Qwen4-35B-A3B-MLX-mixed-3-4bit", help="the build's folder")
    ap.add_argument("--staging", default=None, help="where the release's files wait their turn (default: OUT/_download)")
    args = ap.parse_args(argv)
    out = Path(args.out).expanduser()
    convert_all(Path(args.staging).expanduser() if args.staging else out / "_download", out)


if __name__ == "__main__":
    main()
