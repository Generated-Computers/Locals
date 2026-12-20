"""(jacobi.py) SeqNOR's parallel iteration on Qwen4 decoding. Derived from trace2.py: Record which experts Qwen4-35B-A3B's routers pick, token by token and layer by layer, on real text, WITHOUT
holding the model in memory: the dense weights (2.3 GB) stay resident, each layer's experts (0.37 GB) are read from
the SSD when the layer runs and dropped after it. All texts go through layer l before layer l+1 starts.

Plain mlx-lm modules (no Locals kernels). For each token and layer it keeps the router's logits (float16) and, for
lookahead j in LOOK, the experts layer l+j's router would pick if it read layer l's streams (before layer l's experts)
through its own hyper-connection: a prediction available j layers early.
Stops if the Mac's free memory falls under 15%.
"""
import os, subprocess, sys, time, json, re, glob, struct
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np
import mlx.core as mx
from mlx.utils import tree_flatten, tree_unflatten

sys.path.insert(0, "/Users/you/locals")
BUILD = os.path.expanduser("~/models/Qwen4-35B-A3B-MLX-mixed-3-4bit")
OUT = "/Users/you/locals/results/ssd-research"
LOOK = (1, 2, 4, 8)
TOPP = 32
CHUNK = int(os.environ.get("CHUNK", "256"))
MAXT = int(os.environ.get("MAXT", "1024"))
TAG = os.environ.get("TAG", "trace")
ONLY = os.environ.get("ONLY")


def free_pct() -> int:
    out = subprocess.run(["memory_pressure"], capture_output=True, text=True).stdout
    return int(re.search(r"free percentage: (\d+)%", out).group(1))


SWAP0 = None


def guard(tag):
    global SWAP0
    f = free_pct()
    swap = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout.strip()
    used = float(re.search(r"used = ([\d.]+)M", swap).group(1))
    SWAP0 = used if SWAP0 is None else SWAP0
    print(f"[mem] {tag}: free {f}%  swap used {used:.0f}M  mlx active {mx.get_active_memory()/1e9:.2f} GB peak {mx.get_peak_memory()/1e9:.2f}", flush=True)
    if f < 15 or used > SWAP0 + 300:
        print("free memory under 15% or swap grew: stopping", flush=True)
        sys.exit(3)


def evict(paths):
    for p in paths:
        subprocess.run([OUT + "/evict", p], stdout=subprocess.DEVNULL)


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
shards = sorted(glob.glob(BUILD + "/model-0*.safetensors"))
evict(shards)
print(f"dense weights resident in {time.time()-t0:.1f}s", flush=True)
guard("dense loaded")

# where each layer's experts live
where = {}
for p in shards:
    with open(p, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]; h = json.loads(f.read(n))
    for k in h:
        m = re.match(r"model\.language_model\.layers\.(\d+)\.mlp\.switch_mlp\.(.+)", k)
        if m:
            where.setdefault(int(m.group(1)), {})[m.group(2)] = (p, k)

from locals.models import qwen4_moe

body = model.language_model.model
layers = body.layers
NL = len(layers)
IDX = {id(l): i for i, l in enumerate(layers)}
REC = {}


def feed(self, streams):
    x, weights = self.mlp_hyper_connection(streams)
    REC["logits"] = self.mlp.gate(x)
    return self.mlp_hyper_connection.put(streams, self.mlp(x), weights)


qwen4_moe.DecoderLayer.feed = feed



W = int(os.environ.get("W", "48"))
K = 8

def chat(q):
    try:
        return tok.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True, tokenize=False, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True, tokenize=False)

SRC = """def summarize(values, limit):
    total = 0
    count = 0
    for v in values:
        if v is None:
            continue
        if count >= limit:
            break
        total += v
        count += 1
    if count == 0:
        return 0.0
    return total / count
"""
tasks = {
    "prose": "Explain how photosynthesis and cellular respiration are related, in about three paragraphs.",
    "code": "Write a Python class for an LRU cache with get and put in O(1).",
    "json": "Return a JSON array of 12 countries, each an object with name, capital, continent and population in millions. Output only JSON.",
    "copy_edit": "Rename the variable `total` to `acc` in this function. Output only the code, nothing else.\n\n```python\n" + SRC + "```",
    "russian": "Напиши короткий рассказ (около 250 слов) о маяке и его смотрителе.",
    "primes": "List the first 40 prime numbers separated by commas. Output only the numbers.",
}
prompts = {n: tok.encode(chat(q)) for n, q in tasks.items()}
filler = tok.encode("\n", add_special_tokens=False)[0]
guess = {n: [filler] * W for n in tasks}
# the same copy task with the source text as the first guess (what a lookup draft would propose)
prompts["copy_edit_lookup"] = prompts["copy_edit"]
g0 = tok.encode("```python\n" + SRC.replace("total", "acc") + "```", add_special_tokens=False)
guess["copy_edit_lookup"] = (g0 + [filler] * W)[:W]
names = list(prompts)
extras = body.extras()
for n in names:
    print(f"{n}: prompt {len(prompts[n])} tokens", flush=True)


def run_round(inputs):
    """inputs: name -> token ids (prompt + guesses). Returns name -> (argmax at every position, top-8 sets (T, NL, 8))."""
    caches = {n: model.make_cache() for n in inputs}
    streams, sets = {}, {n: np.zeros((len(inputs[n]), NL, K), np.int16) for n in inputs}
    for n in inputs:
        inp = mx.array([inputs[n]]); h = body.embed_tokens(inp)
        s = mx.concatenate([h] * body.args.hc_count, axis=-1); mx.eval(s); streams[n] = s
    at = 0
    for i, (layer, two) in enumerate(zip(layers, extras)):
        files = {p for p, k in where[i].values()}
        lazy = {}
        for p in files: lazy.update(mx.load(p))
        layer.mlp.switch_mlp.update(tree_unflatten([(name, lazy[k]) for name, (p, k) in where[i].items()]))
        for n in inputs:
            cache = caches[n]; own = cache[at]; extra = cache[at + 1] if two else None
            out = layer(streams[n], mx.array([inputs[n]]), own, extra)
            lg = REC["logits"]; tp = mx.argpartition(-lg, kth=K - 1, axis=-1)[..., :K]
            mx.eval(out, tp); streams[n] = out; sets[n][:, i] = np.sort(np.array(tp[0]), axis=-1)
        at += 2 if two else 1
        lazy = {}
        for p in files: lazy.update(mx.load(p))
        layer.mlp.switch_mlp.update(tree_unflatten([(name, lazy[k]) for name, (p, k) in where[i].items()]))
        del lazy; mx.clear_cache(); evict(files)
    outs = {}
    for n in inputs:
        lgt = model.language_model.lm_head(body.hyper_connection_mixer(streams[n]))
        outs[n] = np.array(mx.argmax(lgt[0], axis=-1)).tolist()
    return outs, sets


hist = {n: dict(g=[], o=[], v=[], sets=[]) for n in names}
done = {n: False for n in names}
t0 = time.time(); prompt_sets = {}
for r in range(1, W + 2):
    live = [n for n in names if not done[n]]
    if not live: break
    inputs = {n: prompts[n] + guess[n][: W - 1] for n in live}
    outs, sets = run_round(inputs)
    for n in live:
        P = len(prompts[n]); o = outs[n][P - 1: P - 1 + W]; g = guess[n]
        v = 1
        while v < W and g[v - 1] == o[v - 1]: v += 1
        if g == o: v = W
        hist[n]["g"].append(list(g)); hist[n]["o"].append(list(o)); hist[n]["v"].append(v)
        hist[n]["sets"].append(sets[n][P - 1:].copy())          # rows: last prompt token, then inputs g_1..g_{W-1}
        prompt_sets[n] = sets[n][: P - 1].copy()
        if g == o: done[n] = True
        guess[n] = list(o)
    print(f"round {r}: {time.time()-t0:.0f}s  verified prefix: " + ", ".join(f"{n} {hist[n]['v'][-1]}" for n in live), flush=True)
    if r % 6 == 0: guard(f"round {r}")
res = {}
for n in names:
    res[n] = dict(prompt=len(prompts[n]), rounds=len(hist[n]["v"]), v=hist[n]["v"], final=tok.decode(hist[n]["o"][-1]), g=hist[n]["g"], o=hist[n]["o"])
    np.savez_compressed(f"{OUT}/jacobi_{n}.npz", sets=np.array(hist[n]["sets"]), prompt_sets=prompt_sets[n])
    print(f"{n}: fixed point after {len(hist[n]['v'])} rounds for {W} tokens; text: {tok.decode(hist[n]['o'][-1])[:90]!r}", flush=True)
json.dump(res, open(f"{OUT}/jacobi.json", "w"), ensure_ascii=False)
guard("end")
