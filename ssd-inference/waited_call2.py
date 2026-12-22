"""(waited_call.py) WHAT IT COSTS THE REAL ENGINE TO WAIT FOR THE GPU AT EVERY LAYER. Exact generation from the SSD must
have each router's result on the CPU before it can read, so it cannot hand layers to the GPU without waiting, as the
engine does in memory. Qwen4-35B-A3B, the whole build in memory (nothing is read from the SSD here), one request, a
token at a time:
  engine        as it runs: each layer handed over without waiting, a layer's operations replayed (mx.compile)
  wait-layer    the same, but the CPU waits for the GPU at the end of every layer
  uncompiled    the engine with each layer's operations made by Python (a split layer cannot be replayed as one)
  wait-router   uncompiled, and the CPU waits for every router's result and copies the experts' numbers to itself,
                as a reader of the SSD must; the rest of the layer is handed over without waiting
  prebuilt      (waited_call2.py) uncompiled; a router's work is handed over at once, the CPU builds the rest of the layer and
                the next layer up to its router meanwhile, then waits for the first router's result, sees the experts'
                numbers, and hands over what it built
  launch-at-router  the same hand-overs without any wait (control)
"""
import sys, time, json
sys.path.insert(0, "/Users/you/locals/results/ssd-research")
from ra_common import guard, BUILD, OUT, np, mx
guard("start", floor=60)
mx.set_cache_limit(256 << 20)
from locals.lm import load
import locals.qwen4_fast as qf
model, tok = load(BUILD)
import ra_common, re, subprocess
def swap_used(): return float(re.search(r"used = ([\d.]+)M", subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout).group(1))
S_START = ra_common.SWAP0; S_LOAD = swap_used(); F_LOAD = ra_common.free_pct()
print(f"[mem] loaded: free {F_LOAD}%  swap used {S_LOAD:.0f}M (grew {S_LOAD - S_START:.0f}M while loading; the user allowed up to 600M)", flush=True)
if F_LOAD < 10 or S_LOAD > S_START + 600: print("stopping: memory", flush=True); sys.exit(3)
def guard(tag, floor=10):
    f = ra_common.free_pct(); u = swap_used(); print(f"[mem] {tag}: free {f}%  swap used {u:.0f}M", flush=True)
    if f < floor or u > S_LOAD + 50: print("free memory under 10% or swap grew after the load: stopping", flush=True); sys.exit(3)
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


PEND = []


def route_pre(logits, k, shared=False):
    """The router's work is handed over at once and the CPU goes on building; it waits for a router's result only when
    the next layer's router is built, and hands the built part over the moment it has seen that result."""
    out = ROUTE(logits, k, shared)
    if PEND: mx.eval(*PEND[0]); SEEN[0] += int(np.array(PEND[0][0]).size); PEND.clear()
    if MODE[0] == "prebuilt": PEND.append(out)
    mx.async_eval(*out); return out


MODE = [""]


def arm(name):
    MODE[0] = name; PEND.clear()
    qf.COMPILE = name in ("engine", "wait-layer"); qf.route = route_wait if name == "wait-router" else route_pre if name in ("prebuilt", "launch-at-router") else ROUTE
    type(body).streams = streams_wait if name == "wait-layer" else STREAMS
    body.hand_over = 0 if name in ("prebuilt", "launch-at-router") else HO


text = open("/Users/you/locals/README.md").read()
ids = tok.encode(text)[:400]
res = {}
for rnd in range(3):
    for name in ("prebuilt", "wait-router", "engine", "launch-at-router"):
        arm(name); cache = lm.make_cache(); SEEN[0] = 0
        mx.eval(lm(mx.array([ids[:16]]), cache), [c.state for c in cache])
        ts = []
        for t in range(16, 16 + 140):
            t0 = time.perf_counter(); y = mx.argmax(lm(mx.array([[ids[t]]]), cache)[0, -1])
            if PEND: mx.eval(*PEND[0]); SEEN[0] += int(np.array(PEND[0][0]).size); PEND.clear()
            mx.eval(y); ts.append((time.perf_counter() - t0) * 1e3)
        ts = np.array(ts[20:]); res.setdefault(name, []).append(dict(median=float(np.median(ts)), mean=float(ts.mean()), p90=float(np.percentile(ts, 90))))
        print(f"round {rnd} {name:12s}: median {np.median(ts):.2f} ms a token, mean {ts.mean():.2f}, p90 {np.percentile(ts, 90):.2f}" + (f" (experts' numbers seen by the CPU: {SEEN[0]})" if SEEN[0] else ""), flush=True)
        del cache; mx.clear_cache(); guard(name); json.dump(res, open(OUT + "/waited_call2.json", "w"), indent=1)
    guard(f"round {rnd}", floor=10)
arm("engine")
json.dump(res, open(OUT + "/waited_call2.json", "w"), indent=1)
print("done", flush=True)
