"""(prefill_ssd.py) A PROMPT READ LAYER BY LAYER FROM THE SSD, ON THE MODEL. Qwen4-35B-A3B with only its dense weights in
memory. The whole prompt goes through a layer at once; the experts its tokens name are read from the build's files
(real cold reads, native threads, as stored: 9 ranges an expert), each ONCE, and applied
  all    : to every (token, expert) pair in one call (needs every named expert of the layer in memory at once), and
  grouped: GROUP experts at a time, each pair's output kept, a token's eight then weighted and summed in their order
           (what a memory of GROUP experts a layer can do).
The two are compared bit for bit, per pair and per layer output. Counted: experts read a prompt token, and the time of
the reads. The computation here is MLX's gather, slow; its time is not the engine's and is not reported.
usage: PROMPT_TOKENS=1024 GROUP=51 prefill_ssd.py"""
import fcntl, ctypes
from ra_common import *

P = int(os.environ.get("PROMPT_TOKENS", "1024")); GROUP = int(os.environ.get("GROUP", "51"))
model, tok = load_dense()
from locals.models import qwen4_moe
body = model.language_model.model; layers = body.layers; NL = len(layers)
IDX = {id(l): i for i, l in enumerate(layers)}
layout = {}
for f, k, dt, sh, off, nb in json.load(open(OUT + "/layout.json")):
    m = re.match(r"model\.language_model\.layers\.(\d+)\.mlp\.switch_mlp\.(\w+)\.(\w+)$", k)
    if m: layout[(int(m.group(1)), m.group(2), m.group(3))] = (f, dt, sh, off, nb)
FDS = {}


def fd_of(f):
    if f not in FDS:
        fd = os.open(BUILD + "/" + f, os.O_RDONLY); fcntl.fcntl(fd, 48, 1); fcntl.fcntl(fd, 45, 0); FDS[f] = fd
    return FDS[f]


RD = ctypes.CDLL(OUT + "/rdlib.dylib"); RD.read_ranges.restype = ctypes.c_double
RD.read_ranges.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]; assert RD.rd_init() == 0
ST = dict(read=0, read_ms=0.0, pairs=0, pair_diff=0, layer_diff=0, maxdiff=0.0, distinct=[])


def slots_for(i):
    """Buffers for all 256 experts of layer i (freed after the layer), as MLX arrays the reads write into."""
    sw = layers[i].mlp.switch_mlp; P_ = {}; T_ = []
    for proj in ("gate_proj", "up_proj", "down_proj"):
        mod = getattr(sw, proj); q = dict(gs=mod.group_size, bits=mod.bits, mode=mod.mode)
        for kind in ("weight", "scales", "biases"):
            f, dt, sh, off, nb = layout[(i, proj, kind)]; per = nb // E
            raw = mx.zeros((E, sh[1], sh[2]), dtype=mx.uint32 if dt == "U32" else mx.uint16); mx.eval(raw)
            arr = raw if dt == "U32" else raw.view(mx.bfloat16); mx.eval(arr)
            mv = memoryview(raw).cast("B"); assert mv.nbytes == E * per and not mv.readonly
            q[kind] = arr; T_.append(dict(fd=fd_of(f), off=off, per=per, addr=ctypes.addressof(ctypes.c_char.from_buffer(mv)), raw=raw))
        P_[proj] = q
    return P_, T_


def read(T_, exs):
    """Experts exs into their own slots (slot = the expert's number), 10 experts (90 ranges) a call; ms."""
    ms = 0.0
    for a in range(0, len(exs), 10):
        tasks = [(q, int(e)) for e in exs[a: a + 10] for q in T_]; n = len(tasks)
        r = RD.read_ranges(0, n, (ctypes.c_int * n)(*[q["fd"] for q, e in tasks]), (ctypes.c_uint64 * n)(*[q["addr"] + e * q["per"] for q, e in tasks]),
                           (ctypes.c_uint64 * n)(*[q["per"] for q, e in tasks]), (ctypes.c_int64 * n)(*[q["off"] + e * q["per"] for q, e in tasks]))
        assert r >= 0; ms += r
    return ms


def experts(i, P_, x, sl):
    act = layers[i].mlp.switch_mlp.activation

    def lin(name, v):
        q = P_[name]
        return mx.gather_qmm(v, q["weight"], q["scales"], q["biases"], rhs_indices=sl, transpose=True, group_size=q["gs"], bits=q["bits"], mode=q["mode"])
    xe = mx.expand_dims(x, (-2, -3))
    return lin("down_proj", act(lin("up_proj", xe), lin("gate_proj", xe))).squeeze(-2)


def feed(self, streams):
    i = IDX[id(self)]; mlp = self.mlp
    x, weights = self.mlp_hyper_connection(streams)                                      # (1, T, D)
    gates = mx.softmax(mlp.gate(x).astype(mx.float32), axis=-1, precise=True); mx.eval(gates, x, weights)
    g = np.array(gates[0]).astype(np.float64); T = g.shape[0]
    order = np.argsort(-g, axis=1)[:, :K]; w = np.take_along_axis(g, order, 1); w = (w / w.sum(1, keepdims=True)).astype(np.float32)
    uniq = np.unique(order); P_, T_ = slots_for(i)
    ST["read_ms"] += read(T_, uniq); ST["read"] += len(uniq); ST["distinct"].append(len(uniq)); ST["pairs"] += T * K
    wt = mx.array(w)[None].astype(x.dtype)[..., None]
    ys_all = experts(i, P_, x, mx.array(order.astype(np.uint32))[None]); mx.eval(ys_all)                 # (1, T, 8, D)
    # grouped: GROUP experts at a time, their pairs only
    ys_g = np.zeros((T, K, x.shape[-1]), np.uint16)
    for a in range(0, len(uniq), GROUP):
        grp = uniq[a: a + GROUP]; tt, kk = np.nonzero(np.isin(order, grp))
        y = experts(i, P_, x[0][mx.array(tt)][:, None], mx.array(order[tt, kk].astype(np.uint32))[:, None, None]); mx.eval(y)   # (n, 1, 1, D)
        ys_g[tt, kk] = np.array(y[:, 0, 0].view(mx.uint16))
    ref = np.array(ys_all[0].view(mx.uint16)); ST["pair_diff"] += int((ref != ys_g).any(-1).sum())
    y_all = (ys_all * wt).sum(axis=-2); y_grp = (mx.array(ys_g).view(mx.bfloat16)[None] * wt).sum(axis=-2); mx.eval(y_all, y_grp)
    d = mx.abs(y_all.astype(mx.float32) - y_grp.astype(mx.float32)).max().item(); ST["maxdiff"] = max(ST["maxdiff"], d); ST["layer_diff"] += int(d > 0)
    out = self.mlp_hyper_connection.put(streams, y_all + mx.sigmoid(mlp.shared_expert_gate(x)) * mlp.shared_expert(x), weights); mx.eval(out)
    del P_, T_; mx.clear_cache()
    return out


qwen4_moe.DecoderLayer.feed = feed
ids = texts21(tok, T=P); res = {}
for n in os.environ.get("TEXTS", "markdown_readme,python_stdlib").split(","):
    t = ids[n][:P]; ST.update(read=0, read_ms=0.0, pairs=0, pair_diff=0, layer_diff=0, maxdiff=0.0, distinct=[])
    cache = model.make_cache(); st = body.streams(mx.array(np.asarray(t, np.int32))[None], cache); mx.eval(st)
    res[n] = dict(tokens=len(t), reads_token=ST["read"] / len(t), distinct_layer=float(np.mean(ST["distinct"])), read_ms_token=ST["read_ms"] / len(t), ms_expert=ST["read_ms"] / ST["read"],
                  pairs=ST["pairs"], pairs_differ=ST["pair_diff"], layers_differ=ST["layer_diff"], maxdiff=ST["maxdiff"], group=GROUP)
    r = res[n]
    print(f"{n}: {r['tokens']} tokens | {r['distinct_layer']:.0f} distinct experts a layer, {r['reads_token']:.2f} experts read a token, {r['read_ms_token']:.2f} ms of reading a token ({r['ms_expert']:.3f} ms an expert, as stored) | "
          f"grouped by {GROUP} against all at once: {r['pairs_differ']} of {r['pairs']} pair outputs differ, {r['layers_differ']} of {NL} layer outputs differ (largest difference {r['maxdiff']:g})", flush=True)
    del cache, st; mx.clear_cache(); guard(n)
json.dump(res, open(f"{OUT}/prefill_ssd_{P}_{GROUP}.json", "w"), indent=1)
