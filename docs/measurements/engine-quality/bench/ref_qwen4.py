"""Qwen4-35B-A3B replies scored by the release itself (bfloat16 weights, float32 activations), although the release
(114 GB) fits neither this Mac's memory nor its disk: the model is run a layer at a time over every reply at once,
and each of the release's files is downloaded when its layers are due and deleted after them.

    python -I ref_qwen4.py --locals CHECKOUT --build BUILD_FOLDER --work DIR --prompts rendered.json --out scores.json RUN.json ...

--source build   scores with the build's own (quantized) weights through the same layer-at-a-time code: a check of
                 this script against ref_score.py, which runs the model's own forward pass.
--source release downloads Qwen/Qwen4-35B-A3B at the revision the build was made from.

The release's files: 1 to 11 hold the n-gram table (only the rows the replies' tokens hash to are kept), 12 to 30
the experts of two or three layers each, 31 to 33 everything else (kept for the whole pass).
"""
import argparse
import json
import os
import re
import sys
import time

import mlx.core as mx
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


class Rows:
    """The n-gram layer's table for the rows the replies need: ``rows(ids)`` as NgramTable gives them."""

    def __init__(self, dim):
        self.dim, self.have = dim, {}

    def rows(self, ids):
        flat = np.asarray(ids).reshape(-1)
        out = np.stack([self.have[int(i)] for i in flat]) if len(flat) else np.zeros((0, self.dim), np.float32)
        return out.reshape(*np.asarray(ids).shape, self.dim)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--locals", required=True)
    ap.add_argument("--build", required=True, help="Locals' build: its config, tokenizer and (for --source build) weights")
    ap.add_argument("--source", default="release", choices=("release", "build"))
    ap.add_argument("--work", required=True, help="where the release's files wait their turn")
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--eos", type=int, default=248046)
    ap.add_argument("--limit", type=int, default=0, help="score only the first N replies of each run (a quick check)")
    ap.add_argument("runs", nargs="+")
    a = ap.parse_args()
    sys.path.insert(0, a.locals)
    sys.path.insert(0, HERE)
    import locals.models as lm
    lm.register()
    from locals import convert_qwen4 as cq
    from locals.models import qwen4_moe as q4

    mx.set_cache_limit(512 << 20)
    cfg = json.load(open(os.path.join(a.build, "config.json")))
    table_spec = cfg.get("ngram_table")
    release = a.source == "release"
    if release:  # plain modules: no quantized layers
        cfg.pop("quantization", None), cfg.pop("quantization_config", None)
    args = q4.ModelArgs.from_dict(cfg)
    model = q4.Model(args)
    body = model.language_model.model
    if not release:
        import mlx.nn as nn
        from mlx_lm.utils import load_model
        import mlx_lm.utils
        from pathlib import Path
        model, _ = mlx_lm.utils.load_model(Path(a.build), lazy=True, strict=False)
        body = model.language_model.model

    # the replies
    prompts = json.load(open(a.prompts))["F_ids"]
    rows, meta = [], []
    for path in a.runs:
        run = json.load(open(path))
        reps = run["replies"][: a.limit] if a.limit else run["replies"]
        for r in reps:
            reply = list(r["tokens"])
            if a.eos in reply:
                reply = reply[: reply.index(a.eos) + 1]
            elif r["finish"] == "stop":
                reply.append(a.eos)
            p = prompts[r["i"]]
            rows.append(p + reply)
            meta.append((path, run.get("label") or os.path.basename(path), len(p), len(reply)))
    log(len(rows), "replies,", sum(len(r) for r in rows), "tokens")

    if release:
        os.makedirs(a.work, exist_ok=True)
        index = json.load(open(os.path.join(a.build, "_convert", "model.safetensors.index.json")))["weight_map"] \
            if os.path.exists(os.path.join(a.build, "_convert", "model.safetensors.index.json")) else None
        if index is None:
            from huggingface_hub import hf_hub_download
            index = json.load(open(hf_hub_download(cq.REPO, "model.safetensors.index.json", revision=cq.REV)))["weight_map"]
        files = sorted(set(index.values()))
        by_file = {f: [k for k, v in index.items() if v == f] for f in files}
        tail = files[-3:]  # everything but the table and the experts
        held = {}

        def need(f):
            if f not in held:
                t = time.time()
                p = cq.fetch(f, a.work, cq.REPO, cq.REV)
                held[f] = mx.load(p)
                log(f"  got {f} ({os.path.getsize(p) / 1e9:.2f} GB, {time.time() - t:.0f} s)")
            return held[f]

        def drop(f):
            if f in held and f not in tail:
                del held[f]
                p = os.path.join(a.work, f)
                if os.path.exists(p):
                    os.remove(p)

        def build_named(names):
            """Release tensors as the build names them, unquantized (convert_qwen4.convert without its quantize)."""
            out = {}
            for name in names:
                t = need(index[name])[name]
                if name.endswith(".mlp.experts.gate_up_proj"):
                    base = name[: -len("experts.gate_up_proj")] + "switch_mlp."
                    mid = t.shape[-2] // 2
                    out[base + "gate_proj.weight"], out[base + "up_proj.weight"] = t[..., :mid, :], t[..., mid:, :]
                elif name.endswith(".mlp.experts.down_proj"):
                    out[name[: -len("experts.down_proj")] + "switch_mlp.down_proj.weight"] = t
                elif name.endswith("conv1d.weight"):
                    out[name] = t.moveaxis(2, 1) if t.shape[-1] != 1 else t
                else:
                    out[name] = t
            return out

        for f in tail:
            need(f)
        rest = [k for k in index if ".layers." not in k and not k.startswith(("mtp.", "model.visual.")) and cq.NGRAM not in k]
        consts = [k for k in index if k.split(".")[-1] in q4.NGRAM_CONSTS]
        w = model.sanitize(build_named(rest + consts))
        model.load_weights([(k, v) for k, v in w.items() if ".layers." not in k], strict=False)
        mx.eval(body.embed_tokens.parameters(), body.hyper_connection_mixer.parameters(), model.language_model.lm_head.parameters())
        ple = next(l.ple for l in body.layers if "ple" in l)
        ple.consts = getattr(model, "_ngram_consts", None)
    else:
        ple = next(l.ple for l in body.layers if "ple" in l)

    # the table's rows the replies need
    if release:
        ids = [ple.ids(np.array([r]), None) for r in rows]
        want = sorted({int(i) for x in ids for i in np.asarray(x).reshape(-1)})
        log(len(want), "table rows needed")
        per = cq.NGRAM_ROWS
        table = Rows(cq.NGRAM_DIM)
        parts = {}
        for i in want:
            parts.setdefault(i // per, []).append(i)
        name_of = {int(k.split(cq.NGRAM)[1].split(".")[0]): k for k in index if cq.NGRAM in k}
        for f in files:
            mine = sorted(p for p in parts if index[name_of[p]] == f)
            if not mine:
                continue
            for p in mine:
                t = need(f)[name_of[p]]
                local = mx.array(np.array(parts[p]) - p * per)
                got = np.array(t[local].astype(mx.float32))
                for i, row in zip(parts[p], got):
                    table.have[i] = row
            drop(f)
            mx.clear_cache()
        ple.table = table

    # a layer at a time over every reply
    t0 = time.time()
    inputs = [mx.array([r]) for r in rows]
    streams = []
    for x in inputs:
        h = body.embed_tokens(x).astype(mx.float32)
        s = mx.concatenate([h] * body.args.hc_count, axis=-1)
        mx.eval(s)
        streams.append(s)
    for i, layer in enumerate(body.layers):
        if release:
            names = [k for k in index if f".layers.{i}." in k and k.startswith("model.language_model.")
                     and cq.NGRAM not in k and k.split(".")[-1] not in q4.NGRAM_CONSTS]
            w = model.sanitize(build_named(names))
            prefix = f"language_model.model.layers.{i}."
            layer.load_weights([(k[len(prefix):], v) for k, v in w.items() if k.startswith(prefix)], strict=False)
        for r in range(len(rows)):
            streams[r] = layer(streams[r], inputs[r], None, None)
            mx.eval(streams[r])
        if release:
            fresh = {k: mx.zeros((1,)) for k, _ in __import__("mlx.utils", fromlist=["tree_flatten"]).tree_flatten(layer.parameters())}
            layer.update(__import__("mlx.utils", fromlist=["tree_unflatten"]).tree_unflatten(list(fresh.items())))
            later = {index[k] for k in index if any(f".layers.{j}." in k for j in range(i + 1, len(body.layers)))}
            for f in list(held):
                if f not in later:
                    drop(f)
        else:
            import ref_score
            fresh = [(k[len(f"language_model.model.layers.{i}."):], v) for k, v in ref_score.lazy_weights(model, a.build).items()
                     if k.startswith(f"language_model.model.layers.{i}.")]
            layer.load_weights(fresh, strict=False)
        mx.clear_cache()
        log(f"layer {i}: {time.time() - t0:.0f} s, active {mx.get_active_memory() / 1e9:.1f} GB, dtype {streams[0].dtype}")

    result = {"ref": cq.REPO + "@" + cq.REV if release else a.build, "source": a.source, "runs": {}}
    per_run = {}
    for r, (path, label, start, n) in enumerate(meta):
        logits = model.language_model.lm_head(body.hyper_connection_mixer(streams[r])).astype(mx.float32)[0]
        logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        want = mx.array(rows[r][start:start + n])
        lp = mx.take_along_axis(logp[start - 1:start - 1 + n], want[:, None], axis=-1)[:, 0]
        agree = mx.argmax(logits[start - 1:start - 1 + n], axis=-1) == want
        mx.eval(lp, agree)
        per_run.setdefault((path, label), []).append({"n": n, "agree": np.array(agree).astype(int).tolist(),
                                                      "logp": [round(float(v), 4) for v in np.array(lp)]})
    rng = np.random.default_rng(0)
    for (path, label), per in per_run.items():
        n, ag, lp = sum(p["n"] for p in per), sum(sum(p["agree"]) for p in per), sum(sum(p["logp"]) for p in per)
        boots = []
        for _ in range(2000):
            pick = rng.integers(0, len(per), len(per))
            boots.append(sum(sum(per[i]["agree"]) for i in pick) / sum(per[i]["n"] for i in pick))
        lo, hi = np.percentile(boots, [2.5, 97.5])
        log(f"{label:28s} {n:5d} tokens: first choice {ag / n:.2%} [{lo:.2%}, {hi:.2%}], mean log-prob {lp / n:.4f}")
        result["runs"][path] = {"label": label, "tokens": n, "top1": ag / n, "top1_lo": float(lo), "top1_hi": float(hi),
                                "mean_logp": lp / n, "replies": per}
    json.dump(result, open(a.out, "w"))


if __name__ == "__main__":
    main()
