"""(ra_exact.py) The exact model on the 21 texts, a layer at a time (as plan_eval.py's first pass): saves, per text, the
streams after the last layer (what the output head reads), and each cell's 8 experts with their weights.
ra_gen.py measures every rule against these. Output: ra_exact.npz (about 190 MB)."""
from ra_common import *

model, tok = load_dense()
from locals.models import qwen4_moe
body = model.language_model.model; layers = body.layers; NL = len(layers)
where = expert_files()
ids = texts21(tok)
print(f"{len(ids)} texts, {sum(len(v) for v in ids.values())} tokens", flush=True)
REC = {}


def feed(self, streams):
    mlp = self.mlp
    x, weights = self.mlp_hyper_connection(streams)
    gates = mx.softmax(mlp.gate(x).astype(mx.float32), axis=-1, precise=True)
    g = np.array(gates[0]).astype(np.float64)
    top = np.argsort(-g, axis=1)[:, :K]; w = np.take_along_axis(g, top, 1); w = w / w.sum(1, keepdims=True)
    REC["top"], REC["w"] = top, w
    y = (mlp.switch_mlp(x, mx.array(top[None].astype(np.int32))) * mx.array(w[None].astype(np.float32)).astype(x.dtype)[..., None]).sum(axis=-2)
    y = y + mx.sigmoid(mlp.shared_expert_gate(x)) * mlp.shared_expert(x)
    return self.mlp_hyper_connection.put(streams, y, weights)


qwen4_moe.DecoderLayer.feed = feed
extras = body.extras()
streams = {}
for n in ids:
    h = body.embed_tokens(mx.array([ids[n]])); st = mx.concatenate([h] * body.args.hc_count, axis=-1); mx.eval(st); streams[n] = st
caches = {n: model.make_cache() for n in ids}
tops = {n: np.zeros((len(ids[n]), NL, K), np.int16) for n in ids}; ws = {n: np.zeros((len(ids[n]), NL, K), np.float32) for n in ids}
at = 0; t00 = time.time()
for i, (layer, two) in enumerate(zip(layers, extras)):
    files = {p for p, k in where[i].values()}
    lazy = {}
    for p in files: lazy.update(mx.load(p))
    layer.mlp.switch_mlp.update(tree_unflatten([(name, lazy[k]) for name, (p, k) in where[i].items()]))
    for n in ids:
        cache = caches[n]; own = cache[at]; extra = cache[at + 1] if two else None
        out = layer(streams[n], mx.array([ids[n]]), own, extra)
        mx.eval(out); streams[n] = out; tops[n][:, i] = REC["top"]; ws[n][:, i] = REC["w"]
        cache[at] = None
        if two: cache[at + 1] = None
    at += 2 if two else 1
    lazy = {}
    for p in files: lazy.update(mx.load(p))
    layer.mlp.switch_mlp.update(tree_unflatten([(name, lazy[k]) for name, (p, k) in where[i].items()]))
    del lazy; mx.clear_cache(); evict(files)
    if i % 13 == 0 or i == NL - 1: guard(f"layer {i} ({time.time()-t00:.0f}s)")
sv = {}
for n in ids:
    st = streams[n][0]; assert st.dtype == mx.bfloat16, st.dtype
    sv[n + "/st"] = np.array(st.view(mx.uint16)); sv[n + "/top"] = tops[n]; sv[n + "/w"] = ws[n]; sv[n + "/ids"] = np.array(ids[n], np.int32)
np.savez(OUT + "/ra_exact.npz", **sv)
lm_head = model.language_model.lm_head
tot = 0.0; cnt = 0
for n in ids:
    lg = lm_head(body.hyper_connection_mixer(streams[n])).astype(mx.float32)[0]; lp = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
    nl = -mx.take_along_axis(lp[:-1], mx.array(ids[n][1:])[:, None], axis=-1)[:, 0]; tot += nl.sum().item(); cnt += nl.size
print(f"exact log-loss {tot/cnt:.4f} nats over {cnt} predictions; saved", flush=True)
if os.path.exists(OUT + "/plan_uses.npz"):
    z = np.load(OUT + "/plan_uses.npz"); same = np.mean([np.mean(np.sort(z[n + "/top"], -1) == np.sort(tops[n], -1)) for n in ids if n + "/top" in z.files and z[n + "/top"].shape == tops[n].shape])
    print(f"same experts as the routing saved by plan_eval.py: {100*same:.2f}% of entries", flush=True)
guard("end")
