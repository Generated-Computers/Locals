"""(waited_call.py) WHAT IT COSTS THE REAL ENGINE TO WAIT FOR THE GPU AT EVERY LAYER. Exact generation from the SSD must
have each router's result on the CPU before it can read, so it cannot hand layers to the GPU without waiting, as the
engine does in memory. Qwen4-35B-A3B, the whole build in memory (nothing is read from the SSD here), one request, a
token at a time:
  engine        as it runs: each layer handed over without waiting, a layer's operations replayed (mx.compile)
  wait-layer    the same, but the CPU waits for the GPU at the end of every layer
  uncompiled    the engine with each layer's operations made by Python (a split layer cannot be replayed as one)
  wait-router   uncompiled, and the CPU waits for every router's result and copies the experts' numbers to itself,
                as a reader of the SSD must; the rest of the layer is handed over without waiting
"""
import sys, time, json
sys.path.insert(0, "/Users/you/locals/results/ssd-research")
from ra_common import guard, BUILD, OUT, np, mx
guard("start", floor=60)
mx.set_cache_limit(1 << 30)
from locals.lm import load
import locals.qwen4_fast as qf
model, tok = load(BUILD)
guard("loaded", floor=10)
lm = getattr(model, "language_model", model); body = lm.model
HO = body.hand_over; ROUTE = qf.route; STREAMS = type(body).streams
print("hand_over", HO, "compile", qf.COMPILE, flush=True)


def streams_wait(self, inputs, cache=None):
    h = self.embed_tokens(inputs); streams = mx.concatenate([h] * self.args.hc_count, axis=-1); at = 0
    for layer, two in zip(self.layers, self.extras()):
        own = cache[at] if cache is not None else None; extra = cache[at + 1] if cache is not None and two else None
        at += 2 if two else 1
        streams = layer(streams, inputs, own, extra); mx.eval(streams)
    draft = getattr(self, "draft", None)
    if draft is not None and cache is not None and len(cache) >= at + draft.cache_entries:
        draft.absorb(streams, h, cache[at: at + draft.cache_entries])
    return streams


SEEN = [0]


def route_wait(logits, k, shared=False):
    out = ROUTE(logits, k, shared); mx.eval(*out); SEEN[0] += int(np.array(out[0]).size); return out


def arm(name):
    qf.COMPILE = name in ("engine", "wait-layer"); qf.route = route_wait if name == "wait-router" else ROUTE
    type(body).streams = streams_wait if name == "wait-layer" else STREAMS


text = open("/Users/you/locals/README.md").read()
ids = tok.encode(text)[:400]
res = {}
for rnd in range(3):
    for name in ("engine", "wait-layer", "uncompiled", "wait-router"):
        arm(name); cache = lm.make_cache(); SEEN[0] = 0
        mx.eval(lm(mx.array([ids[:16]]), cache), [c.state for c in cache])
        ts = []
        for t in range(16, 16 + 140):
            t0 = time.perf_counter(); mx.eval(mx.argmax(lm(mx.array([[ids[t]]]), cache)[0, -1])); ts.append((time.perf_counter() - t0) * 1e3)
        ts = np.array(ts[20:]); res.setdefault(name, []).append(dict(median=float(np.median(ts)), mean=float(ts.mean()), p90=float(np.percentile(ts, 90))))
        print(f"round {rnd} {name:12s}: median {np.median(ts):.2f} ms a token, mean {ts.mean():.2f}, p90 {np.percentile(ts, 90):.2f}" + (f" (experts' numbers seen by the CPU: {SEEN[0]})" if SEEN[0] else ""), flush=True)
        del cache; mx.clear_cache()
    guard(f"round {rnd}", floor=10)
arm("engine")
json.dump(res, open(OUT + "/waited_call.json", "w"), indent=1)
print("done", flush=True)
