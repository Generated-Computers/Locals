"""Check Qwen3.8-Flash-Next on this Mac: that every layer takes its fast path, what a token's step costs and where the
time goes, and (a real build) that it writes sense. Qwen4 only.

    python -m locals.qwen38_check                    # a stand-in with random weights: no download, minutes
    python -m locals.qwen38_check --expert-bits 4 --bits 4      # the same at the fastest build's bits
    python -m locals.qwen38_check ~/models/Qwen3.8-Flash-Next-MLX-8bit

Without a build it makes a stand-in (locals/qwen38_standin.py: the model's real shapes, 32 experts a layer in place of
512, random weights) in ~/.cache/locals/qwen38-standin-<bits>, at the bits the converter gives this Mac's build
unasked (8 GB at 4 bits, 13.5 at 8), which times a token's step as the model's own: a step reads the 10 experts a
layer it picks, whichever they are. Run it at both widths before downloading anything: the two steps say what the
release's own 8 bits cost on this Mac beside the fastest build (convert_qwen38.py says what they buy). A prompt's
speed is the stand-in's best case (a prompt of the real model reads more experts). The report is printed and saved
as JSON beside where it was run: send it back with any question about speed on a machine nobody tuned for.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path


def _sys(name: str) -> str:
    try:
        return subprocess.run(["sysctl", "-n", name], capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception:  # noqa: BLE001
        return ""


def machine() -> dict:
    import mlx.core as mx

    info = mx.device_info()
    return {"chip": _sys("machdep.cpu.brand_string"), "memory_gb": round(int(_sys("hw.memsize") or 0) / 1e9, 1),
            "cores": _sys("hw.perflevel0.physicalcpu") + "P+" + _sys("hw.perflevel1.physicalcpu") + "E", "macos": platform.mac_ver()[0],
            "mlx": mx.__version__, "gpu": info.get("architecture"), "gpu_limit_gb": round(info.get("max_recommended_working_set_size", 0) / 1e9, 1),
            "wired_limit_mb": _sys("iogpu.wired_limit_mb")}


def standin(folder: Path, experts: int = 32, expert_bits=None, bits=None) -> Path:
    """The stand-in's build under ``folder`` (made once), at the bits the converter gives this Mac's build unasked
    or those asked for: a folder for each."""
    from . import convert_qwen38
    from .qwen38_standin import Standin

    expert_bits, bits = convert_qwen38.defaults(os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"), expert_bits, bits)
    folder = folder.parent / (folder.name + convert_qwen38.folder_name(expert_bits, bits).rsplit("MLX", 1)[1])
    if not (folder / "config.json").exists():
        size = (8 if expert_bits <= 4 else 12) + (0 if bits == 4 else 1.5)
        print(f"making a stand-in with random weights in {folder} (about {size:.0f} GB; experts {expert_bits}-bit, other "
              f"large layers {bits}-bit) ...", flush=True)
        convert_qwen38.convert_all(Standin(folder / "_release", experts=experts), folder, expert_bits, bits)
    return folder


def _median(times) -> float:
    times = sorted(times)
    return 1e3 * times[len(times) // 2]


def check(build: Path, tokens: int = 48) -> dict:
    import mlx.core as mx
    import numpy as np

    from . import lm, qwen4_fast, service

    report = {"machine": machine(), "build": str(build)}
    config = json.loads((build / "config.json").read_text())
    real = "release" not in config or config["release"].get("repo") is not None  # (the stand-in's release names no repo)
    report["real_weights"] = real
    recipe = build / "_convert" / "recipe.json"  # (convert_qwen38's: the experts' bits and the other large layers')
    report["bits"] = json.loads(recipe.read_text()) if recipe.exists() else None
    t = time.time()
    if real:
        model, tok = lm.load(str(build))
    else:  # (the stand-in has no tokenizer of its own: the model alone, made fast as lm.load makes it)
        from .models import register

        register()
        from mlx_lm.utils import load_model

        model, tok = lm.patch(load_model(build)[0]), None
    limit = int(mx.device_info()["max_recommended_working_set_size"])
    mx.set_wired_limit(limit)
    weights = mx.get_active_memory()
    mx.set_cache_limit(service.memory_plan(limit, weights)[0])
    text = model.language_model
    body, head = text.model, getattr(text, "mtp", None)
    report.update(load_s=round(time.time() - t, 1), weights_gb=round(weights / 1e9, 2), layers=len(body.layers),
                  experts=body.args.num_experts, draft_head=head is not None, calibration=getattr(text, "_calibration", None),
                  hand_over=int(body.hand_over), draft={"token_cost": text.draft_token_cost, "model_cost": getattr(text, "draft_model_cost", None),
                                                        "min_p": getattr(text, "draft_min_p", None), "depth": getattr(head, "depth", None)})
    vocab = body.args.vocab_size
    feed = np.random.RandomState(0).randint(0, vocab - 1024, size=6000).tolist()
    cache = model.make_cache()
    read = 1024 if limit - weights > (6 << 30) else 256  # (a Mac the weights nearly fill: a shorter prompt)
    t = time.perf_counter()
    out = text(mx.array([feed[:read]]), cache)
    mx.eval(out, [c.state for c in cache])
    t = time.perf_counter() - t
    report["prompt_tokens_per_s"] = round(read / t)
    report["finite"] = bool(mx.isfinite(out[0, -1].astype(mx.float32)).all())
    y, times = int(mx.argmax(out[0, -1]).item()), []
    for _ in range(60):
        t = time.perf_counter()
        y = int(mx.argmax(text(mx.array([[y]]), cache)[0, -1]).item())
        times.append(time.perf_counter() - t)
    step = _median(times[8:])
    report.update(step_ms=round(step, 2), tokens_per_s=round(1e3 / step, 1))
    # which path each layer took for that step
    paths, slow = {}, []
    for i, layer in enumerate(body.layers):
        mixer = layer.linear_attn if layer.is_linear else layer.self_attn
        fns = layer.__dict__.get("_fns") or {}
        name = (type(layer).__name__, type(layer.mlp).__name__, type(layer.attn_hyper_connection).__name__,
                str(getattr(layer.attn_hyper_connection, "_bytes", None)), type(mixer).__name__,
                str(getattr(mixer, "_gdn_ok", "")), "replayed" if any(v is True for v in fns.values()) else "not replayed")
        paths[" ".join(name)] = paths.get(" ".join(name), 0) + 1
        if not (name[0] == "FusedQwen4Layer" and name[1] == "FusedQwen4Moe" and name[3] in ("True", "1", "2")
                and name[4].startswith("FusedQwen4") and name[5] in ("", "True") and name[6] == "replayed"):
            slow.append(i)
    report.update(paths=paths, layers_off_the_fast_path=slow)
    # where the CPU's time in a step goes: making the operations, handing them to the GPU, waiting for the last
    real_async, spent = mx.async_eval, [0.0]

    def timed(*a):
        t0 = time.perf_counter()
        real_async(*a)
        spent[0] += time.perf_counter() - t0

    mx.async_eval = timed
    try:
        graph, hand, wait = [], [], []
        for _ in range(40):
            spent[0] = 0.0
            t0 = time.perf_counter()
            nxt = mx.argmax(text(mx.array([[y]]), cache)[0, -1])
            t1 = time.perf_counter()
            y = int(nxt.item())
            t2 = time.perf_counter()
            graph.append(t1 - t0 - spent[0]), hand.append(spent[0]), wait.append(t2 - t1)
    finally:
        mx.async_eval = real_async
    report["cpu_ms"] = {"making": round(_median(graph[5:]), 2), "handing_over": round(_median(hand[5:]), 2), "last_wait": round(_median(wait[5:]), 2)}
    text.want_states(cache, True)
    at, passes = 2200, {}
    for n in (1, 2, 3, 4, 8):
        times = []
        for _ in range(14):
            x = mx.array([feed[at : at + n]])
            at += 1
            t = time.perf_counter()
            mx.eval(mx.argmax(text(x, cache), axis=-1))
            times.append(time.perf_counter() - t)
            text.rewind(cache, n - 1)
        passes[n] = round(_median(times[3:]), 2)
    report["pass_ms"] = passes
    if head is not None:
        tail, times = cache[-head.cache_entries:], []
        floor, head.min_p = head.min_p, 0.0
        for _ in range(12):
            mx.eval(text(mx.array([[feed[at]]]), cache))
            at += 1
            t = time.perf_counter()
            got = head.draft(feed[at], tail, 2)
            got[0].tolist(), got[1].tolist()
            times.append(time.perf_counter() - t)
        head.min_p = floor
        report["draft_ms_each"] = round(_median(times[2:]) / 2, 2)
    report.update(peak_gb=round(mx.get_peak_memory() / 1e9, 2), active_gb=round(mx.get_active_memory() / 1e9, 2))
    if real:  # the model's own words: a fact, and a little code
        samples = {}
        for name, ask in (("fact", "What is the capital of France? Answer in one short sentence."),
                          ("code", "Write a Python function that returns the n-th Fibonacci number, with a short docstring.")):
            ids = tok.apply_chat_template([{"role": "user", "content": ask}], add_generation_prompt=True, enable_thinking=False)
            c = model.make_cache()
            logits, said, times = text(mx.array([ids]), c)[0, -1], [], []
            for _ in range(tokens):
                nxt = int(mx.argmax(logits).item())
                if nxt in (tok.eos_token_id, body.args.eos_token_id):
                    break
                said.append(nxt)
                t = time.perf_counter()
                logits = text(mx.array([[nxt]]), c)[0, -1]
                mx.eval(logits)
                times.append(time.perf_counter() - t)
            samples[name] = {"text": tok.decode(said), "step_ms": round(_median(times[2:]), 2) if len(times) > 4 else None}
        report["samples"] = samples
        report["fact_right"] = "paris" in samples["fact"]["text"].lower()
    return report


def main(argv=None):
    import argparse

    ap = argparse.ArgumentParser(prog="python -m locals.qwen38_check", description=__doc__.split("\n\n")[0])
    ap.add_argument("build", nargs="?", help="a build made by convert_qwen38 (default: a stand-in with random weights)")
    ap.add_argument("--standin", default="~/.cache/locals/qwen38-standin", help="where the stand-in is made and kept (its bits are added to the name)")
    ap.add_argument("--expert-bits", type=int, default=None, choices=(3, 4, 5, 6, 8), help="the stand-in's experts' bits (default: the converter's for this Mac)")
    ap.add_argument("--bits", type=int, default=None, choices=(4, 8), help="the stand-in's other large layers' bits (default: the converter's for this Mac)")
    ap.add_argument("--out", default=None, help="the report's file (default: qwen38-check-<time>.json here)")
    args = ap.parse_args(argv)
    if args.build and (args.expert_bits or args.bits):
        ap.error("--expert-bits and --bits are the stand-in's: a build has the bits it was converted with")
    build = Path(args.build).expanduser() if args.build else standin(Path(args.standin).expanduser(), expert_bits=args.expert_bits, bits=args.bits)
    report = check(build)
    out = Path(args.out or f"qwen38-check-{time.strftime('%Y%m%d-%H%M%S')}.json")
    out.write_text(json.dumps(report, indent=2))
    m = report["machine"]
    print(f"\n{m['chip']}, {m['memory_gb']} GB, macOS {m['macos']}, MLX {m['mlx']}, GPU {m['gpu']}")
    bits = report.get("bits") or {}
    print(f"{'the model' if report['real_weights'] else 'a stand-in (random weights)'}: {report['weights_gb']} GB in memory, loaded in {report['load_s']} s"
          + (f"; experts {bits['expert_bits']}-bit, other large layers {bits['bits']}-bit" if bits else ""))
    print(f"a token's step: {report['step_ms']} ms ({report['tokens_per_s']} tokens/s, one request, no drafts)")
    print(f"  of which the CPU makes the operations in {report['cpu_ms']['making']} ms and hands them over in {report['cpu_ms']['handing_over']} ms")
    print("a pass of n tokens (a draft's check, n requests' steps): " + ", ".join(f"{n}: {v} ms" for n, v in report["pass_ms"].items()))
    if "draft_ms_each" in report:
        print(f"a draft of the head's: {report['draft_ms_each']} ms; drafts: {report['draft']}")
    print(f"a prompt: {report['prompt_tokens_per_s']} tokens/s" + ("" if report["real_weights"] else " (the stand-in's best case)"))
    print(f"memory at its peak: {report['peak_gb']} GB")
    if report["layers_off_the_fast_path"]:
        print(f"NOT on the fast path: layers {report['layers_off_the_fast_path']} (see 'paths' in the report)")
    else:
        print(f"every one of the {report['layers']} layers took the fast path")
    if not report["finite"]:
        print("the outputs are NOT finite numbers")
    if report["real_weights"]:
        print(f"fact: {report['samples']['fact']['text']!r} ({'right' if report['fact_right'] else 'NOT the expected answer'})")
        print(f"code: {report['samples']['code']['text'][:200]!r}")
    print(f"report: {out}")
    return 0 if report["finite"] and not report["layers_off_the_fast_path"] and report.get("fact_right", True) else 1


if __name__ == "__main__":
    sys.exit(main())
