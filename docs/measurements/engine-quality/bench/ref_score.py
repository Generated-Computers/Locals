"""Replies scored by a reference model (the release at the precision it was published in, activations in float32),
teacher forcing: for each token a server wrote, whether it is the reference's own first choice given the same text
before it, and its log-probability under the reference. A greedy decoder computing the reference exactly would
score 100%.

    python -I ref_score.py [--locals CHECKOUT] --ref FOLDER --prompts rendered.json --out scores.json RUN.json ...

The reference may be larger than this Mac's memory: with --stream a layer's weights are read from the SSD when the
layer runs and dropped after it, so only one layer is in memory at a time (slow, exact, the same arithmetic).
Rows are right-padded and at most --rows are passed together; a causal model's outputs before the padding do not
depend on it (checked by --check: one row alone against the same row in a batch).
"""
import argparse
import glob
import json
import os
import sys
import time

import mlx.core as mx
import numpy as np


LOCALS = None


def lazy_weights(model, folder):
    w = {}
    for f in sorted(glob.glob(os.path.join(folder, "model*.safetensors"))):
        w.update(mx.load(f))
    return model.sanitize(w) if hasattr(model, "sanitize") else w


def find_layers(model):
    """(the list of decoder layers, its dotted path) of an mlx-lm style model."""
    for path in ("model.language_model.layers", "language_model.model.layers", "model.layers", "language_model.layers"):
        obj = model
        try:
            for part in path.split("."):
                obj = getattr(obj, part)
        except AttributeError:
            continue
        if isinstance(obj, list) and obj:
            return obj, path
    raise SystemExit("no layers found")


class Float32Rows:
    """An embedding whose rows come out in float32, so that every activation after it is float32 (the weights stay
    as released: a product of a bfloat16 weight and a float32 activation is computed in float32)."""

    def __init__(self, inner):
        self.inner = inner

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def __call__(self, x):
        return self.inner(x).astype(mx.float32)


def float32_activations(model):
    text = getattr(getattr(model, "model", None), "language_model", None)
    if text is not None and hasattr(type(text), "embed"):  # Inkling 2: the embedding is normed in a method
        plain = type(text).embed
        type(text).embed = lambda self, inputs: plain(self, inputs).astype(mx.float32)
        return "embed()"
    for path in ("language_model.model", "model", "language_model"):
        obj = model
        try:
            for part in path.split("."):
                obj = getattr(obj, part)
        except AttributeError:
            continue
        if hasattr(obj, "embed_tokens"):
            obj.embed_tokens = Float32Rows(obj.embed_tokens)
            return path + ".embed_tokens"
    raise SystemExit("no embedding found")


class Streamed:
    """A layer whose weights are in memory only while it runs."""

    def __init__(self, layer, prefix, model, folder, stats):
        self.layer, self.prefix, self.model, self.folder, self.stats = layer, prefix, model, folder, stats

    def __getattr__(self, name):
        return getattr(self.layer, name)

    def __contains__(self, key):  # (a module is a dict of its parts, and some model code asks it as one)
        return key in self.layer

    def __getitem__(self, key):
        return self.layer[key]

    def __call__(self, *a, **k):
        out = self.layer(*a, **k)
        mx.eval(out)
        fresh = [(key[len(self.prefix):], v) for key, v in lazy_weights(self.model, self.folder).items()
                 if key.startswith(self.prefix)]
        self.layer.load_weights(fresh, strict=False)
        mx.clear_cache()
        self.stats["peak"] = max(self.stats["peak"], mx.get_active_memory())
        return out


def load(folder, stream):
    if LOCALS:
        sys.path.insert(0, LOCALS)
        import locals.models as lm
        lm.register()
    import mlx_lm.utils
    load_model = mlx_lm.utils.load_model  # (after register(): Locals' wrapper tells Qwen4's loader its folder)
    from pathlib import Path
    model, config = load_model(Path(folder), lazy=True, strict=False)
    stats = {"peak": 0}
    print("float32 from", float32_activations(model), flush=True)
    if stream:
        layers, path = find_layers(model)
        for i, layer in enumerate(layers):
            layers[i] = Streamed(layer, f"{path}.{i}.", model, folder, stats)
    return model, config, stats


def passes(model, rows, n_rows):
    """Logits (float32, on the CPU as NumPy) at every position of each row."""
    out = [None] * len(rows)
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]))
    for k in range(0, len(order), n_rows):
        part = order[k:k + n_rows]
        width = max(len(rows[i]) for i in part)
        x = mx.array([rows[i] + [rows[i][-1]] * (width - len(rows[i])) for i in part])
        logits = model(x)
        logits = logits.astype(mx.float32)
        logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        top = mx.argmax(logits, axis=-1)
        mx.eval(logp, top)
        for j, i in enumerate(part):
            out[i] = (logp[j, :len(rows[i])], top[j, :len(rows[i])], str(logits.dtype))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stream", action="store_true")
    ap.add_argument("--rows", type=int, default=8)
    ap.add_argument("--eos", type=int, default=None, help="token a reply that ended by itself is scored as ending with")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--locals", help="a Locals checkout, for the model types mlx-lm does not have")
    a = ap.parse_args()
    global LOCALS
    LOCALS = a.locals
    mx.set_cache_limit(512 << 20)
    prompts = json.load(open(a.prompts))["F_ids"]
    model, config, stats = load(a.ref, a.stream)
    result = {"ref": a.ref, "stream": a.stream, "runs": {}}
    for path in a.runs:
        run = json.load(open(path))
        rows, spans = [], []
        for r in run["replies"]:
            reply = list(r["tokens"])
            if a.eos is not None and a.eos in reply:  # (a server that leaves the end marker in its text)
                reply = reply[:reply.index(a.eos) + 1]
            elif a.eos is not None and r["finish"] == "stop":
                reply.append(a.eos)
            p = prompts[r["i"]]
            rows.append(p + reply)
            spans.append((len(p), len(reply)))
        t0 = time.time()
        got = passes(model, rows, a.rows)
        per = []
        for (start, n), (logp, top, dtype), row in zip(spans, got, rows):
            want = mx.array(row[start:start + n])
            lp = mx.take_along_axis(logp[start - 1:start - 1 + n], want[:, None], axis=-1)[:, 0]
            agree = top[start - 1:start - 1 + n] == want
            per.append({"n": n, "agree": np.array(agree).astype(int).tolist(),
                        "logp": [round(float(v), 4) for v in np.array(lp)]})
        n = sum(p["n"] for p in per)
        ag = sum(sum(p["agree"]) for p in per)
        lp = sum(sum(p["logp"]) for p in per)
        # a 95% interval from resampling the replies
        rng = np.random.default_rng(0)
        boots = []
        for _ in range(2000):
            pick = rng.integers(0, len(per), len(per))
            boots.append(sum(sum(per[i]["agree"]) for i in pick) / sum(per[i]["n"] for i in pick))
        lo, hi = np.percentile(boots, [2.5, 97.5])
        label = run.get("label") or os.path.basename(path)
        print(f"{label:28s} {n:5d} tokens: the reference's first choice {ag / n:.2%} [{lo:.2%}, {hi:.2%}], mean log-prob "
              f"{lp / n:.4f}  ({time.time() - t0:.0f} s, logits {got[0][2]}, peak {max(stats['peak'], mx.get_peak_memory()) / 1e9:.1f} GB)",
              flush=True)
        result["runs"][path] = {"label": label, "tokens": n, "top1": ag / n, "top1_lo": float(lo), "top1_hi": float(hi),
                                "mean_logp": lp / n, "replies": per}
        if a.check:
            one = passes(model, rows[:1], 1)[0]
            d = float(mx.abs(one[0] - got[0][0]).max())
            print(f"  check: row 0 alone against row 0 in its batch: largest log-prob difference {d:.2e}")
    json.dump(result, open(a.out, "w"))


if __name__ == "__main__":
    main()
