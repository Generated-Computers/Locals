"""Zyphra's ZAYA1.5-8B-Diffusion (locals/models/zaya.py, locals/zaya_fast.py) on small random models: the model
against what transformers' modeling_zaya.py computes, written out here in NumPy a row at a time; its canvas as
vLLM's kernels read it; its single-forward decoding against one-token steps; the kernels against the modules; and
the engine's passes."""

import json
import math

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx.utils import tree_flatten, tree_unflatten

from locals import zaya_fast as zf
from locals.models import zaya as z

ARGS = dict(vocab_size=200, hidden_size=128, num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2, head_dim=32,
            moe_intermediate_size=64, num_experts=4, router_hidden_size=32, eos_token_id=199,
            single_forward={"block_size": 16, "markov_rank": 32, "mask_token_id": 4, "draft_head_type": "dspark_markov"})


def _model(seed=0, quantized=False, dtype=mx.float32, **over):
    """Random weights with every scale and bias away from its default, and a router that decides (its last layers
    times 4: experts picked at near-ties would differ by a rounding between two ways of computing the same)."""
    mx.random.seed(seed)
    m = z.Model(z.ModelArgs(**{**ARGS, **over}))
    params = []
    for k, v in tree_flatten(m.parameters()):
        w = mx.random.normal(v.shape) * (0.3 if v.ndim > 1 else 0.2)
        if k.endswith(("scale", "norm.weight", "layernorm.weight")):
            w = w + 1.0
        if "router_mlp" in k and v.ndim > 1:
            w = w * 4
        params.append((k, w))
    m.update(tree_unflatten(params))
    if quantized:
        nn.quantize(m, class_predicate=lambda p, mod: (
            {"group_size": 32 if mod.weight.shape[-1] % 64 else 64, "bits": 4 if "experts" in p else 8}
            if hasattr(mod, "to_quantized") and ".gate." not in p else False))
    if dtype != mx.float32:
        m.set_dtype(dtype)
    mx.eval(m.parameters())
    return m


def _reference(m, toks, canvas=0, anchor=0):
    """transformers' ZayaModel for one text (ZayaCCAProjection, ZayaQKNorm, the rotary embedding, eager attention,
    ZayaRouter, ZayaExperts, ZayaResidualScaling), then ``canvas`` rows of mask tokens after token ``anchor``: a
    canvas row's two tokens before it are the canvas's and, before those, the anchor and the token before it; it
    attends to the text through the anchor and to every canvas row."""
    P = {k: np.array(v.astype(mx.float32)) for k, v in tree_flatten(m.parameters())}
    a = m.args
    H, KV, HD, E = a.num_attention_heads, a.num_key_value_heads, a.head_dim, a.num_experts
    G, S = H // KV, len(toks)
    rows = [dict(tok=t, pos=i, p1=i - 1 if i >= 1 else None, p2=i - 2 if i >= 2 else None, sees=list(range(i + 1)))
            for i, t in enumerate(toks)]
    for r in range(canvas):
        chain = [S + j for j in range(r)][::-1] + [anchor, anchor - 1 if anchor >= 1 else None]
        rows.append(dict(tok=a.single_forward["mask_token_id"], pos=anchor + 1 + r, p1=chain[0], p2=chain[1],
                         sees=list(range(anchor + 1)) + list(range(S, S + canvas))))
    N = len(rows)

    def rms(x, w):
        return w * (x / np.sqrt((x ** 2).mean(-1, keepdims=True) + a.rms_norm_eps))

    def gelu(x):
        return x * 0.5 * (1.0 + np.vectorize(math.erf)(x / math.sqrt(2.0)))

    h = (P["model.embed_tokens.weight"][[r["tok"] for r in rows]] + P["model.input_hidden_states_bias"]) * P["model.input_hidden_states_scale"]
    router = None
    rot = int(HD * a.partial_rotary_factor)
    inv = 1.0 / (a.rope_theta ** (np.arange(0, rot, 2, dtype=np.float32) / rot))
    freqs = np.array([r["pos"] for r in rows], dtype=np.float32)[:, None] * inv
    cos, sin = np.cos(np.concatenate([freqs, freqs], -1))[:, None], np.sin(np.concatenate([freqs, freqs], -1))[:, None]

    def rope(x):  # (rows, heads, HD)
        xr, rest = x[..., :rot], x[..., rot:]
        half = np.concatenate([-xr[..., rot // 2:], xr[..., : rot // 2]], -1)
        return np.concatenate([xr * cos + half * sin, rest], -1)

    for i in range(a.num_hidden_layers):
        L = f"model.layers.{i}."
        A = L + "self_attn.qkv_proj."
        x = rms(h, P[L + "input_layernorm.weight"])
        q0, k0 = x @ P[A + "q_proj.weight"].T, x @ P[A + "k_proj.weight"].T
        qk = np.concatenate([q0, k0], -1)
        zero = np.zeros_like(qk[0])
        wd, bd, wg, bg = (P[A + "conv_qk_depthwise.weight"], P[A + "conv_qk_depthwise.bias"],
                          P[A + "conv_qk_grouped.weight"], P[A + "conv_qk_grouped.bias"])
        mixed = np.zeros_like(qk)
        for n, r in enumerate(rows):  # the padded sequence [.., t-2, t-1, t] through both convolutions (kernel 2 each)
            z2 = qk[r["p2"]] if r["p2"] is not None else zero
            z1 = qk[r["p1"]] if r["p1"] is not None else zero
            d_prev = wd[:, 0, 0] * z2 + wd[:, 0, 1] * z1 + bd
            d_cur = wd[:, 0, 0] * z1 + wd[:, 0, 1] * qk[n] + bd
            for g in range(H + KV):
                sl = slice(g * HD, (g + 1) * HD)
                mixed[n, sl] = wg[sl, :, 0] @ d_prev[sl] + wg[sl, :, 1] @ d_cur[sl] + bg[sl]
        qr, kr = q0.reshape(N, H, HD), k0.reshape(N, KV, HD)
        qres = (qr + np.repeat(kr, G, axis=1)) * 0.5
        kres = qres.reshape(N, KV, G, HD).mean(2)
        query = mixed[:, : H * HD].reshape(N, H, HD) + qres
        key = mixed[:, H * HD:].reshape(N, KV, HD) + kres
        query = query * (HD ** 0.5 / np.linalg.norm(query, axis=-1, keepdims=True))
        key = key * (HD ** 0.5 / np.linalg.norm(key, axis=-1, keepdims=True)) * P[L + "self_attn.qk_norm.temp"][None, :, None]
        query, key = rope(query), rope(key)
        vc, vd = x @ P[A + "v_proj_current.weight"].T, x @ P[A + "v_proj_delayed.weight"].T
        value = np.stack([np.concatenate([vc[n], vd[r["p1"]] if r["p1"] is not None else np.zeros_like(vd[0])]).reshape(KV, HD)
                          for n, r in enumerate(rows)])
        out = np.zeros((N, H, HD), dtype=np.float32)
        for n, r in enumerate(rows):
            for hd in range(H):
                kk, vv = key[r["sees"], hd // G], value[r["sees"], hd // G]
                s = kk @ query[n, hd] * HD ** -0.5
                w = np.exp(s - s.max())
                out[n, hd] = (w / w.sum()) @ vv
        att = out.reshape(N, -1) @ P[L + "self_attn.o_proj.weight"].T
        sc = L + "post_attention_residual_scale."
        h = (att + P[sc + "hidden_states_bias"]) * P[sc + "hidden_states_scale"] + (h + P[sc + "residual_bias"]) * P[sc + "residual_scale"]
        x = rms(h, P[L + "post_attention_layernorm.weight"])
        Gt = L + "mlp.gate."
        state = x @ P[Gt + "down_proj.weight"].T + P[Gt + "down_proj.bias"]
        if i and router is not None:
            state = state + router * P[Gt + "router_states_scale"]
        router = state
        y = rms(state, P[Gt + "router_mlp.norm.weight"])
        y = gelu(y @ P[Gt + "router_mlp.fc1.weight"].T + P[Gt + "router_mlp.fc1.bias"])
        y = gelu(y @ P[Gt + "router_mlp.fc2.weight"].T + P[Gt + "router_mlp.fc2.bias"])
        logits = y @ P[Gt + "router_mlp.out_proj.weight"].T
        probs = np.exp(logits - logits.max(-1, keepdims=True))
        probs = probs / probs.sum(-1, keepdims=True)
        pick = (probs + P[Gt + "balancing_biases"]).argmax(-1)
        up, down = P[L + "mlp.experts.gate_up_proj.weight"], P[L + "mlp.experts.down_proj.weight"]
        mlp = np.zeros_like(h)
        for n in range(N):
            if pick[n] == E:
                continue  # the class that skips the experts
            gu = up[pick[n]] @ x[n]
            gate, u = gu[: len(gu) // 2], gu[len(gu) // 2:]
            mlp[n] = down[pick[n]] @ (gate / (1.0 + np.exp(-gate)) * u) * probs[n, pick[n]]
        sc = L + "post_mlp_residual_scale."
        h = (mlp + P[sc + "hidden_states_bias"]) * P[sc + "hidden_states_scale"] + (h + P[sc + "residual_bias"]) * P[sc + "residual_scale"]
    return rms(h, P["model.norm.weight"])


def _close(a, b, tol=2e-4):
    a, b = np.array(a, dtype=np.float32), np.array(b, dtype=np.float32)
    return float(np.abs(a - b).max()) <= tol * (1.0 + float(np.abs(b).max()))


def test_the_model_is_transformers_computation():
    m = _model()
    toks = [7, 91, 15, 150, 33, 8, 120, 61, 99, 12, 77]
    assert _close(m.model(mx.array([toks]))[0], _reference(m, toks))
    # the skip class: a router that always picks it leaves the experts out
    for layer in m.layers:
        layer.mlp.gate.balancing_biases = mx.array([0.0] * 4 + [50.0])
    assert _close(m.model(mx.array([toks]))[0], _reference(m, toks))


def test_a_canvas_reads_the_text_up_to_its_anchor_and_itself():
    m = _model(1)
    toks = [7, 91, 15, 150, 33, 8, 120, 61]
    for anchor in (len(toks) - 1, 0, 3):
        want = _reference(m, toks, canvas=16, anchor=anchor)
        text = m.model(mx.array([toks]), canvas=(16, anchor))
        assert _close(text[0], want[: len(toks)]) and _close(m.model.canvas_hidden[0], want[len(toks):])
    # the same canvas whatever follows its anchor in the pass, and from a cache as in one pass
    cache = m.make_cache()
    m.model(mx.array([toks[:5]]), cache)
    text = m.model(mx.array([toks[5:]]), cache, canvas=(16, 0))
    want = _reference(m, toks, canvas=16, anchor=5)
    assert _close(text[0], want[5: len(toks)]) and _close(m.model.canvas_hidden[0], want[len(toks):])
    assert cache[0].offset == len(toks)  # (the canvas's keys are not the text's)


def test_a_cache_continues_a_text_as_one_pass_does():
    m = _model(2)
    toks = mx.random.randint(5, 198, (1, 30), key=mx.random.key(1))
    whole = m(toks)
    cache = m.make_cache()
    assert len(cache) == 6  # (keys and values, then the convolution's state, a layer)
    parts = [m(toks[:, :7], cache), m(toks[:, 7:19], cache)] + [m(toks[:, i:i + 1], cache) for i in range(19, 30)]
    assert _close(mx.concatenate(parts, axis=1), whole, 1e-4)


def test_a_pass_is_taken_back():
    m = _model(3)
    toks = mx.random.randint(5, 198, (1, 20), key=mx.random.key(2))
    cache = m.make_cache()
    m(toks[:, :9], cache)
    m.want_states(cache, True)
    m(toks[:, 9:16], cache)
    m.rewind(cache, 4)  # tokens 12..15 go
    got = m(toks[:, 12:20], cache)
    assert _close(got, m(toks)[:, 12:], 1e-4)
    m.want_states(cache, False)
    m(toks[:, :1], cache)
    with pytest.raises(RuntimeError):
        m.rewind(cache, 1)


def _oracle(m, truth, prompt_len, wrong_every=3):
    """make_drafts that drafts the text one-token steps wrote, with a wrong token now and then."""
    calls = [0]

    def make(model, canvas, accepted, last, count, temp, scale, key=None):
        assert canvas.shape == (16, m.args.hidden_size)
        at = calls[0]
        calls[0] += 1
        done = make.done
        toks = list(truth[done: done + count])
        if toks and at % wrong_every == 1:
            j = at % len(toks)
            toks[j] = (toks[j] + 1) % 190 + 5
        return toks, None

    make.done = 1
    return make


def test_single_forward_writes_what_one_token_steps_write(monkeypatch):
    m = _model(4)
    prompt = [9, 40, 77, 150, 23, 68]
    plain = [t for out, _ in z.single_forward(m, prompt, 60, drafts=0) for t in out]
    assert len(plain) == 60
    # the model's own drafts (a random model's are seldom kept: every one is taken back)
    own = list(z.single_forward(m, prompt, 60))
    assert [t for out, _ in own for t in out] == plain
    # drafts that are mostly right: several tokens a pass, the wrong ones replaced by the model's
    make = _oracle(m, plain, len(prompt))
    monkeypatch.setattr(z, "make_drafts", make)
    got, passes = [], 0
    for out, n in z.single_forward(m, prompt, 60):
        got += out
        make.done = len(got)
        passes += 1
    assert got == plain and passes < 20


def test_drawn_drafts_keep_the_models_distribution():
    """Speculative sampling: whatever the drafts' distribution, the first token of a pass follows the model's."""
    mx.random.seed(0)
    p_logits = mx.array([[2.0, 1.0, 0.5, 0.0, -1.0, 0.3], [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]])
    q_logits = mx.array([[0.0, 2.0, 0.0, 1.0, 0.5, -2.0]])
    p = np.array(mx.softmax(p_logits[0]))
    counts, kept, n = np.zeros(6), 0, 4000
    for i in range(n):
        d = int(mx.random.categorical(q_logits[0]).item())
        out = z.verify(p_logits, [d], q_logits, 1.0)
        counts[out[0]] += 1
        kept += len(out) == 2
    assert np.abs(counts / n - p).max() < 0.03
    q = np.array(mx.softmax(q_logits[0]))
    assert abs(kept / n - np.minimum(p, q).sum()) < 0.03  # (a draft is kept with probability sum of min(p, q))
    # the engine's own (its log-weights are the request's, filtered and at its temperature)
    counts = np.zeros(6)
    for i in range(n):
        d = int(mx.random.categorical(q_logits[0]).item())
        counts[zf.verify(p_logits, [d], q_logits)[0]] += 1
    assert np.abs(counts / n - p).max() < 0.03
    assert z.verify(p_logits, [0], None, 0.0) == [0, 5] and z.verify(p_logits, [1], None, 0.0) == [0]  # (greedy)


# --- the kernels -------------------------------------------------------------------------------------------------

def _passes(m, toks, fast):
    """A prompt read by the modules, then passes of one and several tokens, with canvases, one taken back in part."""
    b = m.model
    b._fast = None
    c = m.make_cache()
    b(toks[:, :9], c)
    b._fast = fast
    outs = [b(toks[:, 9:10], c), b(toks[:, 10:11], c), b(toks[:, 11:16], c), b(toks[:, 16:20], c, canvas=(16, 0)), b.canvas_hidden]
    m.want_states(c, True)
    outs += [b(toks[:, 20:26], c, canvas=(16, 0)), b.canvas_hidden]
    m.rewind(c, 3)
    m.want_states(c, False)
    outs += [b(toks[:, 23:24], c), b(toks[:, 24:25], c, canvas=(8, 0)), b.canvas_hidden]
    mx.eval(outs)
    return outs, c


def test_the_kernels_compute_what_the_modules_do():
    m = _model(5, quantized=True)
    toks = mx.random.randint(5, 198, (1, 40), key=mx.random.key(1))
    fast = zf.Fast(m.model, m.args)
    assert fast.ok
    calls = []
    want, c0 = _passes(m, toks, None)
    orig = zf.cca
    zf.cca = lambda *a, **k: calls.append(1) or orig(*a, **k)
    try:
        got, c1 = _passes(m, toks, fast)
    finally:
        zf.cca = orig
    assert len(calls) == 7 * len(m.layers)  # (every pass after the prompt went through them)
    assert all(_close(g, w, 5e-4) for g, w in zip(got, want))
    for a, b in zip(c0, c1):
        if hasattr(a, "cache"):
            assert all(_close(x, y, 5e-4) for x, y in zip(a.cache, b.cache))
        else:
            assert a.offset == b.offset == 25 and _close(a.keys[..., :25, :], b.keys[..., :25, :], 5e-4)
    # a prompt's pass, and rows of different lengths, are the modules'
    assert fast(mx.zeros((1, 64), dtype=mx.int32), m.make_cache()) is None
    # in the weights' own 16-bit type: the same within its rounding
    m16 = _model(5, quantized=True, dtype=mx.bfloat16)
    want, _ = _passes(m16, toks, None)
    got, _ = _passes(m16, toks, zf.Fast(m16.model, m16.args))
    worst = max(float(mx.abs(g.astype(mx.float32) - w.astype(mx.float32)).mean()) / float(mx.abs(w.astype(mx.float32)).mean())
                for g, w in zip(got, want))
    assert worst < 0.1


# --- the engine --------------------------------------------------------------------------------------------------

class _Tok:
    eos_token_ids = [199]

    def decode(self, ids):
        return " ".join(map(str, ids))


def _serve(m, prompts, max_tokens=40, temp=0.0, seed=None, slots=4):
    from mlx_lm.models.cache import LRUPromptCache

    from locals.engine import Controller
    from locals.hybrid_batch import HybridBatchEngine
    from locals.packed import Request

    class Free(Controller):
        eos_ids = [199]

    eng = HybridBatchEngine(m, _Tok(), n_slots=slots, share_prefix=False)
    reqs = [Request(list(p), Free(), max_tokens) for p in prompts]
    for i, r in enumerate(reqs):
        r.pend, r.fed = [], []
        if seed is not None:
            r.seed = seed + i
    waiting = list(reqs)
    eng.serve(lambda block: [waiting.pop(0) for _ in list(waiting)], temp=temp, lru=LRUPromptCache(max_size=4), lru_key="tiny")
    return reqs, eng


def _plain(m, prompt, n):
    fast, m.model._fast = m.model._fast, None
    try:
        return [t for out, _ in z.single_forward(m, prompt, n, drafts=0, eos={199}) for t in out]
    finally:
        m.model._fast = fast


PROMPTS = [[9, 40, 77, 150, 23, 68, 31, 12], [14, 15, 16], [101, 7, 88, 43, 9, 61, 5, 33, 120, 54, 18, 76, 91]]


def test_the_engine_writes_the_models_text_with_its_own_drafts(monkeypatch):
    monkeypatch.setenv("LOCALS_ZAYA_FIRST", "0")
    m = _model(6, quantized=True)
    assert zf.fuse(m) == len(m.layers) and m.mtp.single_forward and m.model._fast is not None
    truth = _plain(m, PROMPTS[0], 40)
    # the model's own drafts (a random model's are refused: its passes stop after the first tries)
    reqs, eng = _serve(m, PROMPTS[:1])
    assert reqs[0].out == truth[: len(reqs[0].out)] and len(reqs[0].out) >= 39
    assert reqs[0].drafted_model[1] > 0 and getattr(reqs[0], "sf_resume", 0) > 0
    # drafts that are mostly right: the canvas rides the passes, kept drafts stay, refused ones are taken back
    sf = m.mtp
    sf.pause, calls = 1, [0]

    def draft_for(r, cache, last, temp, key=None):
        row = sf._row(r, cache)
        if not row:
            return None
        calls[0] += 1
        toks = list(truth[len(r.out): len(r.out) + min(sf.count, sf.rows - row)])
        if toks and calls[0] % 3 == 1:
            toks[calls[0] % len(toks)] = (toks[calls[0] % len(toks)] + 1) % 190 + 5
        return (toks, [1.0] * len(toks), None) if toks else None

    monkeypatch.setattr(sf, "draft_for", draft_for)
    for reuse in (True, False):
        sf.reuse, sf._held = reuse, None
        reqs, eng = _serve(m, PROMPTS[:1])
        r = reqs[0]
        assert r.out == truth[: len(r.out)] and len(r.out) >= 39
        assert eng.counters["drafted"] >= 15 and eng.counters["solo_steps"] < 20
        assert r.drafted_model[0] == eng.counters["drafted"]


def test_requests_together_write_what_each_writes_alone():
    for quantized in (False, True):
        m = _model(7, quantized=quantized)
        if quantized:
            zf.fuse(m)
            m.mtp.first = 1 << 30  # (a token a step: the rows' own passes)
        alone = [_plain(m, p, 24) for p in PROMPTS]
        reqs, eng = _serve(m, PROMPTS, max_tokens=24)
        for r, want in zip(reqs, alone):
            assert r.out == want[: len(r.out)] and len(r.out) >= 23


def test_a_sampled_request_draws_its_drafts(monkeypatch):
    monkeypatch.setenv("LOCALS_ZAYA_FIRST", "0")
    m = _model(8, quantized=True)
    zf.fuse(m)
    a, _ = _serve(m, PROMPTS[:1], temp=0.8, seed=11)
    b, _ = _serve(m, PROMPTS[:1], temp=0.8, seed=11)
    c, _ = _serve(m, PROMPTS[:1], temp=0.8, seed=12)
    assert a[0].out == b[0].out and a[0].out != c[0].out and len(a[0].out) >= 39
    assert a[0].drafted_model[1] > 0  # (drafts were drawn and verified against their own logits)


def test_other_models_are_not_sent_here():
    from mlx_lm.models import qwen3_5

    text = dict(model_type="qwen3_5_text", hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                num_key_value_heads=2, head_dim=16, vocab_size=128, linear_num_value_heads=4, linear_num_key_heads=2,
                linear_key_head_dim=16, linear_value_head_dim=16, full_attention_interval=2, tie_word_embeddings=True)
    other = qwen3_5.Model(qwen3_5.ModelArgs.from_dict({"model_type": "qwen3_5", "text_config": text}))
    assert not zf.is_zaya(other.language_model) and zf.is_zaya(_model(9))
    assert getattr(other.language_model, "mtp", None) is None


# --- the build, the names, the tool calls ------------------------------------------------------------------------

def test_the_converter_makes_a_build_the_model_loads(tmp_path):
    from mlx_lm.utils import load_model

    from locals import convert_zaya
    from locals.models import register

    register()
    args = {**ARGS, "router_hidden_size": 64, "vocab_size": 256}
    args["single_forward"] = {**ARGS["single_forward"], "markov_rank": 64}
    m = _model(10, **args)
    release, out = tmp_path / "release", tmp_path / "build"
    release.mkdir()
    layers, rest, heads = {}, {}, {}
    for k, v in tree_flatten(m.parameters()):
        v = v.astype(mx.bfloat16)
        if k.startswith("draft."):  # the release's names and shapes
            name = {"draft.output.weight": "diffusion_output_layer.weight", "draft.markov_w1.weight": "diffusion_markov_head.w1",
                    "draft.markov_w2.weight": "diffusion_markov_head.w2"}[k]
            heads[name] = v.T if name.endswith("w2") else v
        elif ".experts." in k:
            layers[k[: -len(".weight")]] = v
        elif ".layers." in k:
            layers[k] = v
        else:
            rest[k] = v
    files = {"model-00001-of-00002.safetensors": layers, "model-00002-of-00002.safetensors": rest, "draft-heads.safetensors": heads}
    index = {}
    for name, tensors in files.items():
        mx.save_safetensors(str(release / name), tensors)
        index.update({k: name for k in tensors})
    (release / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))
    (release / "config.json").write_text(json.dumps({"model_type": "zaya", **args}))
    for name in ("generation_config.json", "tokenizer.json", "tokenizer_config.json"):
        (release / name).write_text("{}")
    (release / "chat_template.jinja").write_text("{{ bos_token }}")
    convert_zaya.convert_all(out, release=release)
    cfg = json.loads((out / "config.json").read_text())
    q = cfg["quantization"]
    assert q["bits"] == 4 and q["model.embed_tokens"]["bits"] == 8 and q["draft.markov_w2"]["bits"] == 8
    assert q["model.layers.0.self_attn.qkv_proj.q_proj"]["bits"] == 8 and "draft.output" not in q
    assert not any(".gate." in k for k in q)  # (the routers are not quantized)
    built, _ = load_model(out)
    assert isinstance(built.layers[0].mlp.experts.gate_up_proj, type(built.layers[0].mlp.experts.down_proj))
    assert built.layers[0].mlp.experts.gate_up_proj.bits == 4 and built.model.embed_tokens.bits == 8
    assert built.draft.markov_w2.weight.shape[0] == 256 and built.layers[1].mlp.gate.down_proj.weight.dtype == mx.bfloat16
    # the build's tensors are the release's: quantized ones within their bits' error, the others as they were
    want = dict(tree_flatten(m.parameters()))

    def error(mod, name, w=None):
        back = mx.dequantize(mod.weight, mod.scales, mod.biases, mod.group_size, mod.bits).astype(mx.float32)
        ref = want[name].astype(mx.bfloat16).astype(mx.float32)
        return float(mx.sqrt(mx.sum(mx.square(back - ref)) / mx.sum(mx.square(ref))))

    assert error(built.layers[1].mlp.experts.gate_up_proj, "model.layers.1.mlp.experts.gate_up_proj.weight") < 0.15
    assert error(built.layers[2].mlp.experts.down_proj, "model.layers.2.mlp.experts.down_proj.weight") < 0.15
    assert error(built.model.embed_tokens, "model.embed_tokens.weight") < 0.02
    assert error(built.layers[0].self_attn.o_proj, "model.layers.0.self_attn.o_proj.weight") < 0.02
    assert error(built.draft.markov_w2, "draft.markov_w2.weight") < 0.02  # (turned to (vocabulary, rank))
    for name in ("model.layers.1.mlp.gate.router_mlp.fc1.weight", "model.layers.0.self_attn.qkv_proj.conv_qk_grouped.weight",
                 "model.layers.2.post_mlp_residual_scale.residual_scale", "model.norm.weight"):
        got = dict(tree_flatten(built.parameters()))[name]
        assert got.dtype == mx.bfloat16 and mx.array_equal(got, want[name].astype(mx.bfloat16))
    logits = built(mx.array([[9, 40, 77, 150, 23, 68, 31, 12]]))
    assert logits.shape == (1, 8, 256) and bool(mx.all(mx.isfinite(logits.astype(mx.float32))))
    before = sorted(p.name for p in out.glob("model-*.safetensors"))
    convert_zaya.convert_all(out, release=release)  # (a second run finds every file done)
    assert sorted(p.name for p in out.glob("model-*.safetensors")) == before


def test_the_name_is_the_builds_folder(tmp_path, monkeypatch):
    from locals import defaults

    monkeypatch.setenv("HOME", str(tmp_path))
    build = defaults.zaya_build()
    assert build == str(tmp_path / "models" / "ZAYA1.5-8B-Diffusion-MLX-mixed-4-8bit")
    for name in ("zaya", "zaya1.5", "ZAYA1.5-8B", "zaya1.5-8b-diffusion"):
        assert defaults.model_id(name) == build
    assert defaults.is_zaya_build(build) and not defaults.zaya_ready(build)
    assert not defaults.is_zaya_build(defaults.MODELS["qwen3.5-4b"])
    assert defaults.short_name(build) == "zaya1.5-8b-diffusion-mlx-mixed-4-8bit"


def test_tool_calls_in_zayas_own_tags():
    import re

    from locals import formats

    template = "<zyphra_tool_call>\n<function=example>\n<parameter=p>\nv\n</parameter>\n</function>\n</zyphra_tool_call>"
    fmt = formats.detect_from_template(template)
    assert fmt.name == "zaya_xml" and fmt.opener == "<zyphra_tool_call>"
    assert formats.detect_from_template("<tool_call>\n<function=example>\n<parameter=p>").name == "qwen_xml"
    one = "<zyphra_tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</zyphra_tool_call>"
    two = one + "\n" + one.replace("Paris", "Rome</zyphra_tool_call>") + "\n"
    assert fmt.parse_calls(one) == [("get_weather", {"city": "Paris"})]
    assert fmt.parse_calls(two)[1] == ("get_weather", {"city": "Rome</zyphra_tool_call>"})  # (a value may hold the tag)
    assert fmt.count_complete("Let me check.\n" + two) == 2 and fmt.cut_after("x" + two, 1) == "x" + one
    grammar = fmt.reply_regex(["get_weather"], "auto")
    for reply in ("No tool needed.", one, one + "\n", two):
        assert re.fullmatch(grammar, reply, re.S), reply
    assert not re.fullmatch(grammar, one.replace("zyphra_tool_call", "tool_call"), re.S)
    assert not re.fullmatch(grammar, "text <function=x>", re.S)
