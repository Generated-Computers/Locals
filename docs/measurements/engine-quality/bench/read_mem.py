"""read_mem.py BUILD TOKENS CHUNKS : what reading a prompt costs in memory, in process (no server). For each chunk size
a fresh cache reads a TOKENS-token document a chunk at a time; a line a chunk: seconds, MLX's peak above what was
in use before the pass, what stays in use, the Mac's free memory. Stops under 6% free."""
import os, re, subprocess, sys, time

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import mlx.core as mx
import sets
from locals import lm, service


def free():
    return int(re.search(r"free percentage: (\d+)%", subprocess.run(["memory_pressure"], capture_output=True, text=True).stdout).group(1))


build, tokens, chunks = sys.argv[1], int(sys.argv[2]), [int(c) for c in sys.argv[3].split(",")]
model, tok = lm.load(build)
limit = int(mx.device_info()["max_recommended_working_set_size"])
weights = mx.get_active_memory()
pool, margin = service.memory_plan(limit, weights)
mx.set_cache_limit(pool)
print(f"loaded: active {weights / 1e9:.2f} GB, limit {limit / 1e9:.2f}, pool {pool / 1e6:.0f} MB, free {free()}%", flush=True)
ids = tok.encode(sets.long_doc(int(tokens * 1.1), 0)[0])[:tokens]
text = model.language_model if hasattr(model, "language_model") else model
for chunk in chunks:
    cache = model.make_cache()
    mx.clear_cache()
    base = mx.get_active_memory()
    t_all = time.time()
    for at in range(0, len(ids), chunk):
        mx.reset_peak_memory()
        before, t0 = mx.get_active_memory(), time.time()
        out = text.model(mx.array([ids[at: at + chunk]]), cache)  # (the body alone, as the engine reads a prompt)
        mx.eval(out, [c.state for c in cache])
        del out
        dt, f = time.time() - t0, free()
        print(f"chunk {chunk:5d} at {at:6d}: {dt:5.2f} s  peak +{(mx.get_peak_memory() - before) / 1e6:6.0f} MB  held +"
              f"{(mx.get_active_memory() - base) / 1e6:6.0f} MB  pool {mx.get_cache_memory() / 1e6:5.0f} MB  free {f}%", flush=True)
        if f < 6:
            print("stopped: under 6% free", flush=True)
            os._exit(0)
    print(f"chunk {chunk}: {len(ids) / (time.time() - t_all):.0f} tokens/s", flush=True)
    del cache
