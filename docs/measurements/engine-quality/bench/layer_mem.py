"""layer_mem.py BUILD ROWS : the peak memory of each half of the first layers for a pass of ROWS tokens (in process)."""
import sys, time
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import mlx.core as mx
import sets
from locals import lm, service

build, rows = sys.argv[1], int(sys.argv[2])
model, tok = lm.load(build)
mx.set_cache_limit(service.memory_plan(int(mx.device_info()["max_recommended_working_set_size"]), mx.get_active_memory())[0])
all_ids = tok.encode(sets.long_doc(int(rows * 4.4), 0)[0])
body = model.language_model.model
cache = model.make_cache()
CLEAR = len(sys.argv) > 3


def step(name, fn):
    if CLEAR:
        mx.clear_cache()
    mx.reset_peak_memory()
    b, t = mx.get_active_memory(), time.time()
    out = fn()
    mx.eval(out)
    pk = (mx.get_peak_memory() - b) / 1e6
    if pk > 2500:
        print(f"   layer {i:2d} {name:8s} {time.time() - t:5.3f} s  peak +{pk:6.0f} MB  kept +{(mx.get_active_memory() - b) / 1e6:5.0f} MB", flush=True)
    return out


for c in range(4):
    ids = mx.array([all_ids[c * rows: (c + 1) * rows]])
    print(f"chunk at {c * rows}", flush=True)
    h = body.embed_tokens(ids)
    streams = mx.concatenate([h] * body.args.hc_count, axis=-1)
    mx.eval(streams)
    at = 0
    base0 = mx.get_active_memory()
    for i, (layer, two) in enumerate(zip(body.layers, body.extras())):
        own, extra = cache[at], (cache[at + 1] if two else None)
        at += 2 if two else 1
        a, m = layer.attn_hyper_connection, layer.mlp_hyper_connection
        if "ple" in layer:
            streams = step("ngram", lambda: (streams.astype(mx.float32) + layer.ple(streams, ids, extra).astype(mx.float32)).astype(streams.dtype))
        x, weights = step("read", lambda: a(streams))
        y = step("mix", lambda: layer.mixed(x, own, extra))
        normed, streams = step("norm", lambda: m.norm(streams, (y, weights)))
        x, weights = step("read2", lambda: m.read(normed, streams.shape[:-1]))
        e = step("experts", lambda: layer.mlp(x))
        streams = step("put", lambda: m.put(streams, e, weights))
        del x, y, e, normed
        if c == 2 and i % 2 == 1:
            print(f"   after layer {i:2d}: in use +{(mx.get_active_memory() - base0) / 1e6:5.0f} MB MB", flush=True)
    mx.eval([c_.state for c_ in cache])
