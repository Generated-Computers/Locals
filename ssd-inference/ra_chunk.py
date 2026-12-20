"""(ra_chunk.py) Is the exact model the same function whether a text goes through it whole, in pieces, or a token at a
time? One text, a layer at a time, in chunks of c tokens (the layer's cache carried from chunk to chunk): the KL
between the outputs of the different chunkings, and each one's log-loss."""
from ra_common import *

model, tok = load_dense()
from locals.models import qwen4_moe
body = model.language_model.model; layers = body.layers; NL = len(layers)
where = expert_files()
name = os.environ.get("TEXT", "chat_code"); ids = texts21(tok)[name]; T = len(ids)
CS = [int(c) for c in os.environ.get("CS", "512,64,8,1").split(",")]


def feed(self, streams):
    mlp = self.mlp
    x, weights = self.mlp_hyper_connection(streams)
    gates = mx.softmax(mlp.gate(x).astype(mx.float32), axis=-1, precise=True)
    g = np.array(gates[0]).astype(np.float64)
    top = np.argsort(-g, axis=1)[:, :K]; w = np.take_along_axis(g, top, 1); w = w / w.sum(1, keepdims=True)
    y = (mlp.switch_mlp(x, mx.array(top[None].astype(np.int32))) * mx.array(w[None].astype(np.float32)).astype(x.dtype)[..., None]).sum(axis=-2)
    y = y + mx.sigmoid(mlp.shared_expert_gate(x)) * mlp.shared_expert(x)
    return self.mlp_hyper_connection.put(streams, y, weights)


qwen4_moe.DecoderLayer.feed = feed
extras = body.extras()
h = body.embed_tokens(mx.array([ids])); st0 = mx.concatenate([h] * body.args.hc_count, axis=-1); mx.eval(st0)
streams = {c: [st0[:, lo: lo + c] for lo in range(0, T, c)] for c in CS}
caches = {c: model.make_cache() for c in CS}
at = 0; t00 = time.time()
for i, (layer, two) in enumerate(zip(layers, extras)):
    files = {p for p, k in where[i].values()}
    lazy = {}
    for p in files: lazy.update(mx.load(p))
    layer.mlp.switch_mlp.update(tree_unflatten([(nm, lazy[k]) for nm, (p, k) in where[i].items()]))
    for c in CS:
        cache = caches[c]; own = cache[at]; extra = cache[at + 1] if two else None; outs = []
        for j, s in enumerate(streams[c]):
            out = layer(s, mx.array([ids[j * c: j * c + c]]), own, extra); mx.eval(out); outs.append(out)
        streams[c] = outs; cache[at] = None
        if two: cache[at + 1] = None
    at += 2 if two else 1
    lazy = {}
    for p in files: lazy.update(mx.load(p))
    layer.mlp.switch_mlp.update(tree_unflatten([(nm, lazy[k]) for nm, (p, k) in where[i].items()]))
    del lazy; mx.clear_cache(); evict(files)
    if i % 13 == 0 or i == NL - 1: guard(f"layer {i} ({time.time()-t00:.0f}s)")
lm_head = model.language_model.lm_head
LP = {}
for c in CS:
    lg = lm_head(body.hyper_connection_mixer(mx.concatenate(streams[c], axis=1))).astype(mx.float32)[0]; LP[f"chunks of {c}"] = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
tm = OUT + "/ra_exact_tm.npz"
if os.path.exists(tm) and name + "/st" in np.load(tm).files:
    lg = lm_head(body.hyper_connection_mixer(mx.array(np.load(tm)[name + "/st"]).view(mx.bfloat16)[:, None]))[:, 0].astype(mx.float32); LP["ra_gen.py, token by token, 4 rows"] = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
tgt = mx.array(ids[1:])
print(f"{name}, {T} tokens")
for k, lp in LP.items():
    print(f"   {k:36s} log-loss {(-mx.take_along_axis(lp[:-1], tgt[:, None], axis=-1)).mean().item():.4f}")
ks = list(LP)
print("KL (row || column), positions 16 on:")
for a in ks:
    print(f"   {a:36s} " + " ".join(f"{(mx.exp(LP[a]) * (LP[a] - LP[b])).sum(axis=-1)[16:].mean().item():7.4f}" for b in ks))
guard("end")
