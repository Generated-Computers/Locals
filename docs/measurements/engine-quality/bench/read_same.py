"""read_same.py BUILD OUT TOKENS CHUNK : a prompt's pass in process; saves the body's output, every cache array and the
next token's logits (float32) to OUT.npz, to compare two versions of the engine bit for bit."""
import sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import mlx.core as mx, numpy as np
import sets
from locals import lm, service

import os
if os.environ.get("NOSLICE"):
    from locals.models import qwen4_moe
    qwen4_moe.PLE.SLICE = 10 ** 9
if os.environ.get("NOREAD"):
    from locals import qwen4_fast
    qwen4_fast.READ_ROWS = 10 ** 9
build, out, tokens, chunk = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
model, tok = lm.load(build)
mx.set_cache_limit(service.memory_plan(int(mx.device_info()["max_recommended_working_set_size"]), mx.get_active_memory())[0])
ids = tok.encode(sets.long_doc(int(tokens * 1.1), 1)[0])[:tokens]
text, cache, save = model.language_model, model.make_cache(), {}
for at in range(0, tokens - 1, chunk):
    h = text.model(mx.array([ids[at: min(at + chunk, tokens - 1)]]), cache)
    mx.eval(h, [c.state for c in cache])
    save[f"h{at}"] = np.array(h.astype(mx.float32))
logits = model(mx.array([ids[-1:]]), cache=cache)
save["logits"] = np.array(logits.astype(mx.float32))
k = 0
for c in cache:
    st = c.state
    for a in (st if isinstance(st, (list, tuple)) else [st]):
        if isinstance(a, mx.array):
            save[f"c{k}"] = np.array(a.astype(mx.float32)); k += 1
np.savez(out, **save)
print("saved", len(save), "arrays; next token", int(save["logits"][0, -1].argmax()), flush=True)
