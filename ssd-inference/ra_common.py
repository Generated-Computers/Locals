"""Shared by ra_exact.py and ra_gen.py: the memory guard, the model with only its dense weights in memory, the texts."""
import os, subprocess, sys, time, json, re, glob, struct
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np
import mlx.core as mx
from mlx.utils import tree_flatten, tree_unflatten

sys.path.insert(0, "/Users/you/locals")
BUILD = os.path.expanduser("~/models/Qwen4-35B-A3B-MLX-mixed-3-4bit")
OUT = "/Users/you/locals/results/ssd-research"
K, E = 8, 256
SWAP0 = None


def free_pct() -> int:
    out = subprocess.run(["memory_pressure"], capture_output=True, text=True).stdout
    return int(re.search(r"free percentage: (\d+)%", out).group(1))


def guard(tag, floor=15):
    global SWAP0
    f = free_pct()
    swap = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout.strip()
    used = float(re.search(r"used = ([\d.]+)M", swap).group(1))
    SWAP0 = used if SWAP0 is None else SWAP0
    print(f"[mem] {tag}: free {f}%  swap used {used:.0f}M  mlx active {mx.get_active_memory()/1e9:.2f} GB peak {mx.get_peak_memory()/1e9:.2f}", flush=True)
    if f < floor or used > SWAP0 + 300:
        print(f"free memory under {floor}% or swap grew: stopping", flush=True)
        sys.exit(3)


def evict(paths):
    for p in paths:
        subprocess.run([OUT + "/evict", p], stdout=subprocess.DEVNULL)


def load_dense():
    """The model with its dense weights (2.3 GB) in memory and every expert tensor left as a lazy array (never evaluated)."""
    guard("start")
    mx.set_wired_limit(mx.device_info()["max_recommended_working_set_size"])
    mx.set_cache_limit(256 << 20)
    from locals.models import register
    register()
    from mlx_lm import load
    t0 = time.time()
    model, tok = load(BUILD, lazy=True)
    dense = [v for k, v in tree_flatten(model.parameters()) if "switch_mlp" not in k]
    mx.eval(dense)
    evict(shards())
    print(f"dense weights resident in {time.time()-t0:.1f}s", flush=True)
    guard("dense loaded")
    return model, tok


def shards():
    return sorted(glob.glob(BUILD + "/model-0*.safetensors"))


def expert_files():
    """layer -> {tensor name under switch_mlp: (file, key)}"""
    where = {}
    for p in shards():
        with open(p, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]; h = json.loads(f.read(n))
        for k in h:
            m = re.match(r"model\.language_model\.layers\.(\d+)\.mlp\.switch_mlp\.(.+)", k)
            if m:
                where.setdefault(int(m.group(1)), {})[m.group(2)] = (p, k)
    return where


def chat(tok, q, a=""):
    try: p = tok.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True, tokenize=False, enable_thinking=False)
    except TypeError: p = tok.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True, tokenize=False)
    return p + a


def texts21(tok, T=512):
    """The 21 texts of plan_eval.py (10,541 tokens at T = 512), in its order."""
    import textwrap, heapq, argparse, json as _j, collections, shlex, statistics, difflib

    def read(path, n=40000):
        with open(path, "r", errors="replace") as f:
            return f.read(n)
    man = subprocess.run("man tar | col -b", shell=True, capture_output=True, text=True).stdout
    answers = json.load(open(OUT + "/chat_texts.json"))
    texts = {"python_stdlib": read(textwrap.__file__), "man_tar": man, "markdown_readme": read("/Users/you/locals/README.md"),
             "chat_code": chat(tok, *answers["chat_code"]), "chat_explain": chat(tok, *answers["chat_explain"]), "chat_russian": chat(tok, *answers["chat_russian"])}
    for m in (heapq, argparse, _j.decoder, collections, shlex, statistics, difflib):
        texts["py_" + m.__name__] = read(m.__file__)[3000:]
    for c in ("ls", "find", "ssh", "curl", "awk"):
        t = subprocess.run(f"man {c} | col -b", shell=True, capture_output=True, text=True).stdout
        if len(t) > 6000: texts["man_" + c] = t[1500:]
    for p in sorted(glob.glob("/Users/you/locals/docs/*/README.md"))[:3]:
        texts["doc_" + p.split("/")[-2]] = read(p)
    return {n: tok.encode(t)[:T] for n, t in texts.items()}
