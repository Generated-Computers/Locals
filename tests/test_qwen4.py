"""Alibaba's Qwen4-35B-A3B (locals/models/qwen4_moe.py) on a small random model: its own parts, each against what
transformers' modeling_qwen4_moe.py computes, written out here in NumPy."""

import mlx.core as mx
import numpy as np
import pytest

from locals.models import qwen4_moe as q

ARGS = dict(hidden_size=64, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=32,
            linear_num_value_heads=4, linear_num_key_heads=2, linear_key_head_dim=16, linear_value_head_dim=16,
            num_experts=4, num_experts_per_tok=2, moe_intermediate_size=32, shared_expert_intermediate_size=32,
            hc_lowrank=8, ple_embed_dim=64, vocab_size=100, eos_token_id=99, indexer_head_dim=16, indexer_budget=8)


class Table:
    """(a stand-in for the build's n-gram file: 1,000 rows of 4, so 16 heads give ``ple_embed_dim`` 64)"""

    def __init__(self):
        self.all = np.random.RandomState(0).randn(1000, 4).astype(np.float32)

    def rows(self, ids):
        return self.all[ids.reshape(-1) % 1000].reshape(*ids.shape, 4)


CONSTS = (np.array([3, 5, 7], dtype=np.int64), np.arange(16, dtype=np.int64) * 50, np.array([47] * 16, dtype=np.int64))


def _model(seed=0):
    mx.random.seed(seed)
    m = q.TextModel(q.TextArgs(**ARGS))
    mx.eval(m.parameters())
    for layer in m.layers:
        if "ple" in layer:
            layer.ple.table, layer.ple.consts = Table(), CONSTS
    return m


def test_a_cache_continues_a_text_as_one_pass_does():
    """Chunks, then a token at a time, past the attention's budget (8 tokens here: the indexer chooses), with the
    n-gram layer's convolution and last tokens, the gated delta layers' states and the indexer's groups in caches."""
    m = _model()
    toks = mx.random.randint(0, 98, (1, 30), key=mx.random.key(1))
    whole = m(toks)
    cache = m.make_cache()
    assert len(cache) == 6  # (four layers; the n-gram layer's state and the attention layer's indexer)
    parts = [m(toks[:, :7], cache), m(toks[:, 7:19], cache)] + [m(toks[:, i:i + 1], cache) for i in range(19, 30)]
    got = mx.concatenate(parts, axis=1)
    assert float(mx.abs(got - whole).max()) < 1e-4 * (1 + float(mx.abs(whole).max()))


def test_ngram_rows_are_the_references_hash():
    """A token's 16 rows: its bigram and trigram, each token times its multiplier, xor-ed, modulo a head's prime,
    plus the head's offset; the text before an end-of-text token is not part of an n-gram, and a cache's last two
    tokens continue one."""
    ple = _model().layers[1].ple
    toks = np.array([[5, 9, 99, 4, 6, 8]], dtype=np.int64)
    mult, offsets, sizes = CONSTS
    eos = 99

    def want(t0, t1, t2):
        bi = (t0 * mult[0]) ^ (t1 * mult[1])
        tri = bi ^ (t2 * mult[2])
        return [int(bi % sizes[h] + offsets[h]) for h in range(8)] + [int(tri % sizes[h] + offsets[h]) for h in range(8, 16)]

    ids = ple.ids(toks, None)
    assert ids.shape == (1, 6, 16)
    assert ids[0, 0].tolist() == want(5, eos, eos)  # (nothing before the text's first token)
    assert ids[0, 1].tolist() == want(9, 5, eos)
    assert ids[0, 2].tolist() == want(eos, 9, 5)
    assert ids[0, 3].tolist() == want(4, eos, eos)  # (the end-of-text token starts a new text)
    assert ids[0, 5].tolist() == want(8, 6, 4)
    assert ple.ids(toks[:, 4:], toks[:, 2:4]).tolist() == ids[:, 4:].tolist()  # (continued from a cache)


def test_a_sublayer_reads_a_mix_of_the_streams_and_writes_into_each():
    """GatedResidual: each stream normed on its own, a low-rank sigmoid weight on every number, the mean over the
    streams; the output goes into stream s with weight 2 sigmoid(w_s / 4)."""
    m = _model()
    g = m.layers[0].attn_hyper_connection
    streams = mx.random.normal((1, 3, 256))
    x, weights = g(streams)
    s = np.array(streams).reshape(1, 3, 4, 64)
    normed = s / np.sqrt((s ** 2).mean(-1, keepdims=True) + 1e-6) * np.array(g.hc_norm.weight).reshape(4, 64)
    flat = normed.reshape(1, 3, 256)
    low = flat @ np.array(g.input_mix_weight_down.weight).T / 4
    mix = 1 / (1 + np.exp(-((low / (1 + np.exp(-low))) @ np.array(g.input_mix_weight_up.weight).T)))
    assert np.allclose(np.array(x), (mix.reshape(1, 3, 4, 64) * normed).mean(-2), atol=1e-4)
    w = 2 / (1 + np.exp(-(flat @ np.array(g.block_inject_weight.weight).T) / 4))
    assert np.allclose(np.array(weights), w, atol=1e-4)
    out = mx.random.normal((1, 3, 64))
    got = np.array(q.GatedResidual.inject(streams, out, weights)).reshape(1, 3, 4, 64)
    assert np.allclose(got, s + np.array(out)[:, :, None, :] * w[..., None], atol=1e-4)


def test_attention_sees_the_chosen_groups_and_the_unfinished_one():
    """Past its budget a query attends to the groups of four the indexer scores highest among the finished ones
    before it, and to the unfinished group it is in; within the budget, to every token up to itself. A pass of
    several tokens says so with a mask, a token's step gathers those keys: the same ones."""
    attn = _model().layers[3].self_attn
    ix = attn.indexer
    x = mx.random.normal((1, 22, 64))
    qk = ix.index_qk_proj(x)
    raw = qk[..., ix.heads * ix.dims:]
    iq = attn._index_queries(qk, mx.arange(22)[None])
    gvals = attn._store(raw, None, [0])
    assert gvals.shape == (1, 1, 22, 16)
    got = np.array(gvals[0, 0])
    assert not got[[i for i in range(22) if i % 4 != 3]].any()  # (a group's key is at its last token, 22 tokens: five)
    third = q.rotate(ix.k_layernorm(raw[:, 8:12].astype(mx.float32).mean(axis=1, keepdims=True)), mx.array([[8]]), attn.rope_dims, attn.theta)
    assert np.abs(got[11] - np.array(third[0, 0])).max() < 1e-5
    plain = np.array(attn._plain([0], [0], 8, 8))[0, 0]  # (two groups: within the budget of 8 tokens)
    assert np.array_equal(plain, np.tril(np.ones((8, 8), dtype=bool))) and attn._plain([0], [0], 1, 9) is None
    mask = np.array(attn._masks(iq, gvals, [0], [0], 22, 22))[0, 0]
    scores = np.maximum(np.einsum("lhd,gd->lhg", np.array(iq[0]), got[3::4]), 0).sum(1) / 4.0
    for p in (11, 14, 21):
        finished = (p + 1) // 4
        top = set(np.argsort(-scores[p, :finished], kind="stable")[:2].tolist())  # (budget 8 tokens: 2 groups)
        seen = {4 * g + i for g in top for i in range(4)} | set(range(4 * finished, p + 1))
        assert set(np.nonzero(mask[p])[0].tolist()) == seen, p
        idx, valid = attn._selected(iq[:, p:p + 1], gvals[:, :, :p + 1], [p], [0], p + 1)
        assert set(np.array(idx[0])[np.array(valid[0])].tolist()) == seen, p
        # (the same with three columns of padding before the text, as a row of a batch has)
        padded = mx.concatenate([mx.zeros((1, 1, 3, 16)), gvals[:, :, :p + 1]], axis=2)
        idx, valid = attn._selected(iq[:, p:p + 1], padded, [p], [3], p + 4)
        assert set(np.array(idx[0])[np.array(valid[0])].tolist()) == {c + 3 for c in seen}, p


BUILD = dict(linear_key_head_dim=128, linear_value_head_dim=128, num_experts=32, num_experts_per_tok=4,
             moe_intermediate_size=64, shared_expert_intermediate_size=64, hc_lowrank=64)


def _as_built(path, module):
    """The build's bits: experts 3 (their down projections 4), the routers, the small gated delta projections and
    the hyper-connections 8, other projections 4."""
    import mlx.nn as nn

    if not hasattr(module, "to_quantized") or not isinstance(module, nn.Linear) and "switch_mlp" not in path:
        return False
    if "switch_mlp" in path:
        return {"bits": 4 if "down" in path else 3, "group_size": 64}
    if any(t in path for t in ("linear_attn.in_proj_a", "linear_attn.in_proj_b", "hyper_connection", "mlp.gate", "shared_expert_gate", "fc_")):
        return {"bits": 8, "group_size": 64}
    return False if any(t in path for t in ("lm_head", "ple", "index")) else {"bits": 4, "group_size": 64}


def _built(dtype=mx.float32, fused=False, seed=0):
    import mlx.nn as nn

    from locals import qwen4_fast

    mx.random.seed(seed)
    m = q.TextModel(q.TextArgs(**{**ARGS, **BUILD}))
    nn.quantize(m, class_predicate=_as_built)
    if dtype != mx.float32:
        m.set_dtype(dtype)
    mx.eval(m.parameters())
    for layer in m.layers:
        if "ple" in layer:
            layer.ple.table, layer.ple.consts = Table(), CONSTS
    if fused:
        assert qwen4_fast.fuse(m) == 4
    return m


def _near(x, y, tol):
    x, y = x.astype(mx.float32), y.astype(mx.float32)
    return float(mx.abs(x - y).max()) <= tol * (1 + float(mx.abs(y).max()))


def test_the_fused_model_is_the_model():
    """qwen4_fast's layers (gated delta, attention, hyper-connections, experts) against the modules', float32, to
    rounding: a prompt, a token at a time and a few at a time (a draft's check) past the attention's budget, and a
    long pass (more rows than the few-row kernels take)."""
    ref, fused = _built(), _built(fused=True)
    layer = fused.layers[0]
    assert [type(x).__name__ for x in (layer, layer.mlp, layer.attn_hyper_connection, layer.linear_attn)] == [
        "FusedQwen4Layer", "FusedQwen4Moe", "FusedQwen4GatedResidual", "FusedQwen4GatedDeltaNet"]
    assert type(fused.layers[3].self_attn).__name__ == "FusedQwen4Attention"
    toks = mx.random.randint(0, 98, (1, 90), key=mx.random.key(5))
    a, b = ref.make_cache(), fused.make_cache()
    for lo, hi in ((0, 5), (5, 6), (6, 9), (9, 13), (13, 14), (14, 30), (30, 34), (34, 35), (35, 80), (80, 81), (81, 84)):
        assert _near(fused(toks[:, lo:hi], b), ref(toks[:, lo:hi], a), 1e-5), (lo, hi)


def test_the_expert_kernels_are_the_experts():
    """16-bit activations (what the expert kernels take): a few rows through the fused block's kernels against the
    module's graph on the same weights, to the rounding of bf16."""
    ref, fused = _built(mx.bfloat16), _built(mx.bfloat16, fused=True)
    toks = mx.random.randint(0, 98, (1, 12), key=mx.random.key(6))
    a, b = ref.make_cache(), fused.make_cache()
    for lo, hi in ((0, 8), (8, 9), (9, 12)):
        assert _near(fused(toks[:, lo:hi], b), ref(toks[:, lo:hi], a), 0.08), (lo, hi)


def test_routing_is_the_top_logits_and_their_softmax():
    from locals import qwen4_fast

    if not mx.metal.is_available():
        pytest.skip("Metal kernels")
    rs = np.random.RandomState(0)
    for rows in (1, 3, 16):
        logits = rs.randn(rows, 257).astype(np.float32)
        logits[0, 5] = logits[0, 9]  # (a tie goes to the lower expert)
        got = qwen4_fast.route(mx.array(logits), 8)
        want = np.argsort(-logits[:, :256], axis=-1, kind="stable")[:, :8]
        top = np.take_along_axis(logits[:, :256], want, -1)
        soft = np.exp(top - top[:, :1])
        assert np.array_equal(np.array(got[0]), want)
        assert np.abs(np.array(got[1]) - soft / soft.sum(-1, keepdims=True)).max() < 1e-6
        assert np.array_equal(np.array(got[2]), np.argsort(want.reshape(-1), kind="stable"))
        assert np.abs(np.array(got[3]) - 1 / (1 + np.exp(-logits[:, 256]))).max() < 1e-6


def test_ngram_rows_read_from_the_file(tmp_path):
    """The table's reader (threads for the rows not seen lately, the last ones kept) against the file's own rows."""
    rs = np.random.RandomState(1)
    table, scales = rs.randint(-127, 128, (500, 8)).astype(np.int8), rs.rand(500).astype(np.float16)
    table.tofile(tmp_path / "t.i8"), scales.tofile(tmp_path / "s.f16")
    t = q.NgramTable(tmp_path, {"file": "t.i8", "scales": "s.f16", "rows": 500, "dim": 8})
    t.KEEP = 64
    for shape in ((1, 3, 16), (1, 40, 16), (2, 1, 16)):
        ids = rs.randint(0, 500, shape)
        want = table[ids.reshape(-1)].astype(np.float32) * scales[ids.reshape(-1)].astype(np.float32)[:, None]
        assert np.array_equal(t.rows(ids), want.reshape(*shape, 8)) and len(t.seen) <= 64


@pytest.mark.parametrize("fused", [False, True])
def test_texts_together_are_each_text_alone(fused):
    """Three texts of different lengths, past the attention's budget: read alone and merged into the engine's batch
    of rows (left padding), or read together padded on the right; then a token each at a time. Every row's logits
    are its text's alone (the attention's positions and padding, the indexer's keys as a KV cache, the gated delta
    layers' and the n-gram layer's states at each row's own end). Then a row leaves and the others go on."""
    from mlx_lm.models.cache import ArraysCache, BatchKVCache

    from locals.hybrid_batch import _merge_layerwise, _prepare_ragged

    m = _built(fused=fused)
    lens = [9, 21, 30]
    texts = [[int(t) for t in mx.random.randint(0, 98, (n + 10,), key=mx.random.key(10 + n)).tolist()] for n in lens]
    alone = []
    for t, n in zip(texts, lens):
        c = m.make_cache()
        m(mx.array([t[:n]]), c)
        alone.append([m(mx.array([[t[n + i]]]), c)[0, -1] for i in range(10)])

    def merged(caches):
        cache = _merge_layerwise(caches)
        for c in cache:
            if isinstance(c, ArraysCache):
                c.left_padding = None
        return cache

    def steps(cache, rows, lo, hi):
        for i in range(lo, hi):
            out = m(mx.array([[texts[b][lens[b] + i]] for b in rows]), cache)
            for j, b in enumerate(rows):
                assert _near(out[j, -1], alone[b][i], 2e-5), (b, i)

    caches = []
    for t, n in zip(texts, lens):
        caches.append(m.make_cache())
        m(mx.array([t[:n]]), caches[-1])
    cache = merged(caches)
    assert sum(isinstance(c, BatchKVCache) for c in cache) == 2  # (the attention's keys and values, the indexer's)
    steps(cache, [0, 1, 2], 0, 6)
    for c in cache:
        c.filter(mx.array([0, 2]))
    steps(cache, [0, 2], 6, 10)

    cache = merged([m.make_cache() for _ in lens])
    x = mx.array([t[:n] + [0] * (max(lens) - n) for t, n in zip(texts, lens)])
    _prepare_ragged(cache, lens)
    for i in range(0, max(lens), 7):
        m(x[:, i:i + 7], cache)
        mx.eval([c.state for c in cache])
    for c in cache:
        c.finalize()
    steps(cache, [0, 1, 2], 0, 10)


def test_a_pass_is_taken_back():
    """``rewind``: six tokens read, four taken back, then the text continued, against the text read straight (the
    gated delta layers' states, the attention's keys, the indexer's groups, the n-gram layer's window and tokens)."""
    m = _built(fused=True)
    toks = mx.random.randint(0, 98, (1, 40), key=mx.random.key(7))
    a, b = m.make_cache(), m.make_cache()
    m.want_states(a, True)
    m(toks[:, :21], a), m(toks[:, :21], b)
    m(toks[:, 21:27], a)
    m.rewind(a, 4)
    assert _near(m(toks[:, 23:40], a), m(toks[:, 21:40], b)[:, 2:], 1e-5)


def _head(m, seed=3):
    """A drafting head of random weights, quantized as the build's, made ``m``'s."""
    import mlx.nn as nn

    from locals import qwen4_fast

    mx.random.seed(seed)
    head = q.Draft(m.args)
    nn.quantize(head, class_predicate=_as_built)
    mx.eval(head.parameters())
    own = len(m.make_cache())
    assert qwen4_fast.bind_draft(m, head=head) and m.mtp is head and len(m.make_cache()) == own + head.cache_entries
    head.min_p = 0.0  # (random weights are sure of nothing: every draft asked for)
    return head


def test_the_drafting_head_reads_with_the_model():
    """The head's caches are kept by the model's own passes: what the head drafts after a text read a token at a
    time, a few at a time, in the engine's batch of rows (merged, or read together padded on the right) and after a
    pass taken back is what it drafts after the text read alone in one pass; drafting leaves the caches as they
    were."""
    import copy

    from mlx_lm.models.cache import ArraysCache

    from locals.hybrid_batch import _merge_layerwise, _prepare_ragged

    m = _built(fused=True)
    head = _head(m)
    lens = [9, 21, 30]
    texts = [[int(t) for t in mx.random.randint(0, 98, (n + 10,), key=mx.random.key(10 + n)).tolist()] for n in lens]

    def read(t, sizes):
        c, at = m.make_cache(), 0
        for n in sizes:
            m(mx.array([t[at: at + n]]), c)
            mx.eval([x.state for x in c])
            at += n
        return c

    def drafted(cache, anchor):
        tail = cache[len(cache) - head.cache_entries:]
        before = [(c.offset if isinstance(c.offset, int) else c.offset.tolist(), getattr(c, "_idx", None)) for c in tail[:2]]
        toks, probs = head.draft(anchor, tail, 3)
        after = [(c.offset if isinstance(c.offset, int) else c.offset.tolist(), getattr(c, "_idx", None)) for c in tail[:2]]
        assert before == after and toks.shape == probs.shape == (3,)
        return toks.tolist(), probs

    def same(got, want):
        assert got[0] == want[0] and _near(got[1], want[1], 1e-4), (got, want)

    alone = [read(t, [n]) for t, n in zip(texts, lens)]
    want = [drafted(c, t[n]) for c, t, n in zip(alone, texts, lens)]
    same(drafted(alone[1], texts[1][lens[1]]), want[1])  # (a draft changes nothing: the same again)
    assert drafted(alone[1], 5)[1].tolist() != want[1][1].tolist()  # (and it reads the token it is given)
    for b, (t, n) in enumerate(zip(texts, lens)):
        same(drafted(read(t, [1] * n), t[n]), want[b])
        same(drafted(read(t, [4] * (n // 4) + [n % 4] * (n % 4 > 0)), t[n]), want[b])

    def row(cache, b):
        one = copy.deepcopy(cache)
        for c in one:
            c.filter(mx.array([b]))
        return one

    cache = _merge_layerwise([read(t, [n]) for t, n in zip(texts, lens)])
    for c in cache:
        if isinstance(c, ArraysCache):
            c.left_padding = None
    for b, (t, n) in enumerate(zip(texts, lens)):
        same(drafted(row(cache, b), t[n]), want[b])
    m(mx.array([[t[n]] for t, n in zip(texts, lens)]), cache)  # (a step of all the rows, then each drafts on)
    for b, (t, n) in enumerate(zip(texts, lens)):
        same(drafted(row(cache, b), t[n + 1]), drafted(read(t, [n + 1]), t[n + 1]))

    cache = _merge_layerwise([m.make_cache() for _ in lens])
    for c in cache:
        if isinstance(c, ArraysCache):
            c.left_padding = None
    x = mx.array([t[:n] + [0] * (max(lens) - n) for t, n in zip(texts, lens)])
    _prepare_ragged(cache, lens)
    for i in range(0, max(lens), 7):
        m(x[:, i:i + 7], cache)
        mx.eval([c.state for c in cache])
    for c in cache:
        c.finalize()
    for b, (t, n) in enumerate(zip(texts, lens)):
        same(drafted(row(cache, b), t[n]), want[b])

    t, n = texts[2], lens[2]
    c = read(t, [n - 2])
    m.want_states(c, True)
    m(mx.array([t[n - 2:n] + [3, 4, 5, 6]]), c)
    m.rewind(c, 4)
    same(drafted(c, t[n]), want[2])


def test_writing_with_drafts_is_the_models_own_text():
    """qwen4_draft.write with a drafting head of random weights (its drafts are wrong: every round takes a pass
    back) writes the tokens the model writes a token a pass."""
    import mlx.nn as nn

    from locals import qwen4_draft, qwen4_fast

    m = _built(fused=True)
    mx.random.seed(3)
    head = q.Draft(m.args)
    nn.quantize(head, class_predicate=_as_built)
    mx.eval(head.parameters())
    qwen4_fast.fuse_layer(head.layers[0]), qwen4_fast.fuse_hyper(head.hyper_connection_mixer)
    prompt = [int(x) for x in mx.random.randint(0, 98, (21,), key=mx.random.key(4)).tolist()]
    cache = m.make_cache()
    logits, plain = m(mx.array([prompt]), cache)[0, -1], []
    for _ in range(30):
        plain.append(int(mx.argmax(logits).item()))
        logits = m(mx.array([[plain[-1]]]), cache)[0, -1]
    for drafts in (0, 2, 5):
        w = qwen4_draft.write(m, head, prompt, max_tokens=30, drafts=drafts)
        assert w.tokens == plain and w.kept <= w.drafted <= w.rounds * drafts, drafts
    stop_tok = plain[9]
    assert qwen4_draft.write(m, head, prompt, max_tokens=30, drafts=3, stop=[stop_tok]).tokens == plain[: plain.index(stop_tok) + 1]


def test_a_fused_gated_delta_step_is_the_reference_step():
    """qwen4_fast: the layer's four input projections as two products and a token's step in Qwen3.5's kernel with
    a sigmoid for its output gate, against the module's own computation (float32: to rounding)."""
    import mlx.nn as nn

    from locals import qwen4_fast

    def model():
        mx.random.seed(0)
        m = q.TextModel(q.TextArgs(**{**ARGS, "linear_key_head_dim": 128, "linear_value_head_dim": 128}))
        nn.quantize(m, group_size=64, bits=8, class_predicate=lambda p, mod: isinstance(mod, nn.Linear) and "linear_attn.in_proj" in p)
        mx.eval(m.parameters())
        for layer in m.layers:
            if "ple" in layer:
                layer.ple.table, layer.ple.consts = Table(), CONSTS
        return m

    ref, fused = model(), model()
    assert qwen4_fast.fuse(fused) == 3 and fused.layers[0].linear_attn._sigmoid_gate
    toks = mx.random.randint(0, 98, (1, 20), key=mx.random.key(2))
    a, b = ref.make_cache(), fused.make_cache()
    assert float(mx.abs(ref(toks[:, :6], a) - fused(toks[:, :6], b)).max()) < 1e-5
    for i in range(6, 20):
        x, y = ref(toks[:, i:i + 1], a), fused(toks[:, i:i + 1], b)
        assert float(mx.abs(x - y).max()) < 1e-4 * (1 + float(mx.abs(x).max())), i


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
def test_a_prompts_pass_that_waits_is_the_pass(dtype, monkeypatch):
    """A long pass (qwen4_fast.READ_ROWS rows or more) evaluates each layer's cache with the layer, waits for each
    half of a layer where memory is short (READ_WAIT), and makes the n-gram layer's gate SLICE tokens at a time:
    the numbers of the pass made in one piece, bit for bit, in its output and in every cache."""
    from locals import qwen4_fast

    m = _built(dtype=dtype, fused=True)
    toks = mx.random.randint(0, 98, (1, 300), key=mx.random.key(11))

    def read(rows, wait, piece):
        monkeypatch.setattr(qwen4_fast, "READ_ROWS", rows)
        monkeypatch.setattr(qwen4_fast, "READ_WAIT", wait)
        monkeypatch.setattr(q.PLE, "SLICE", piece)
        cache = m.make_cache()
        out = [m.model(toks[:, :200], cache), m.model(toks[:, 200:], cache)]
        states = [a for c in cache for a in (c.state if isinstance(c.state, (list, tuple)) else [c.state]) if isinstance(a, mx.array)]
        mx.eval(out, states)
        return out + states

    whole = read(10 ** 9, False, 10 ** 9)
    for wait in (False, True):
        got = read(128, wait, 32)
        assert len(got) == len(whole) and all(mx.array_equal(a, b).item() for a, b in zip(got, whole)), wait


def test_a_tokens_state_is_counted_from_the_sizes():
    """``kv_bytes_per_token`` (the engine's memory guard asks) is what a token adds to the caches in 16 bits: the
    attention layers' keys and values and their indexers'."""
    from mlx_lm.models.cache import KVCache

    m = _model()
    cache = m.make_cache()
    m(mx.random.randint(0, 98, (1, 12), key=mx.random.key(2)), cache)
    per = sum(2 * (c.keys.shape[1] * c.keys.shape[3] + c.values.shape[1] * c.values.shape[3]) for c in cache if isinstance(c, KVCache))
    assert per == m.kv_bytes_per_token > 0


def test_sparse_flash_decode_matches_reference_split_and_multitoken():
    """Zero-copy split-K sparse GQA Flash-Decode (DH=256, IK=128, SPLIT=16/8) matches plain Attention across L=1, L=4,
    L=16, budget-straddling segments, and padded multi-row batches."""
    import mlx.nn as nn
    from mlx_lm.models.cache import BatchKVCache, KVCache

    from locals import qwen4_fast

    if not mx.metal.is_available():
        pytest.skip("Metal kernels")

    def make_attn(dtype=mx.float32):
        mx.random.seed(23)
        args = q.TextArgs(hidden_size=256, num_hidden_layers=1, num_attention_heads=16, num_key_value_heads=2,
                          head_dim=256, indexer_n_heads=4, indexer_kv_heads=1, indexer_head_dim=128,
                          indexer_budget=68, indexer_compress_ratio=4, layer_types=["full_attention"], ple_layer_ids=[])
        attn = q.Attention(args)
        nn.quantize(attn, group_size=64, bits=4, class_predicate=lambda p, m: isinstance(m, nn.Linear) and "index" not in p)
        if dtype != mx.float32:
            attn.set_dtype(dtype)
        mx.eval(attn.parameters())
        return attn

    ref, fused = make_attn(mx.float32), make_attn(mx.float32)
    assert qwen4_fast.fuse_attention(fused)
    x = mx.random.normal((1, 140, 256), key=mx.random.key(9))
    rc, re, fc, fe = KVCache(), KVCache(), KVCache(), KVCache()
    # Prefill 66 tokens (just below 68 budget), straddle budget with L=6 (66..72), then L=1, L=4, L=16 past budget
    for lo, hi in ((0, 66), (66, 72), (72, 73), (73, 77), (77, 93), (93, 94), (94, 98), (98, 140)):
        yr = ref(x[:, lo:hi], rc, re)
        yf = fused(x[:, lo:hi], fc, fe)
        assert _near(yf, yr, 1e-5), (lo, hi)

    # Multi-row batch with left-padding (one row under budget at len 20, two rows past budget at len 85 and 110)
    lens = [20, 85, 110]
    xs = [mx.random.normal((1, n + 4, 256), key=mx.random.key(30 + n)).astype(mx.bfloat16) for n in lens]
    ref_b, fused_b = make_attn(mx.bfloat16), make_attn(mx.bfloat16)
    assert qwen4_fast.fuse_attention(fused_b)
    f_cs, f_es, want = [], [], []
    for xb, n in zip(xs, lens):
        rc_i, re_i = KVCache(), KVCache()
        ref_b(xb[:, :n], rc_i, re_i)
        fc_i, fe_i = KVCache(), KVCache()
        fused_b(xb[:, :n], fc_i, fe_i)
        want.append([ref_b(xb[:, n + s : n + s + 1], rc_i, re_i) for s in range(4)])
        f_cs.append(fc_i)
        f_es.append(fe_i)
    bc, be = BatchKVCache.merge(f_cs), BatchKVCache.merge(f_es)
    for s in range(4):
        step_x = mx.concatenate([xb[:, n + s : n + s + 1] for xb, n in zip(xs, lens)], axis=0)
        got = fused_b(step_x, bc, be)
        for b in range(3):
            assert _near(got[b : b + 1], want[b][s], 2e-2), (b, s)


@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal kernels")
def test_sparse_flash_decode_multirow_multitoken_and_qkv_ik_zero_cow():
    import mlx.nn as nn
    from mlx_lm.models.cache import BatchKVCache
    from locals import qwen4_fast

    mx.random.seed(33)
    ref = q.TextModel(q.TextArgs(**{**ARGS, **BUILD}))
    nn.quantize(ref, group_size=64, bits=4)
    ref.set_dtype(mx.bfloat16)
    for layer in ref.layers:
        if "ple" in layer:
            layer.ple.table, layer.ple.consts = Table(), CONSTS
    mx.eval(ref.parameters())

    mx.random.seed(33)
    fus = q.TextModel(q.TextArgs(**{**ARGS, **BUILD}))
    nn.quantize(fus, group_size=64, bits=4)
    fus.set_dtype(mx.bfloat16)
    for layer in fus.layers:
        if "ple" in layer:
            layer.ple.table, layer.ple.consts = Table(), CONSTS
    mx.eval(fus.parameters())
    assert qwen4_fast.fuse(fus) == 4
    attn = fus.layers[3].self_attn
    assert getattr(attn, "_qkv_ik", None) is not None

    B = 4
    pads = [0, 3, 1, 5]
    def make_bcache(m):
        out = []
        for c in m.make_cache():
            if type(c).__name__ == "KVCache":
                out.append(BatchKVCache(list(pads)))
            else:
                out.append(c)
        return out
    ca, cb = make_bcache(ref), make_bcache(fus)
    prefill = mx.random.randint(0, 95, (B, 20), key=mx.random.key(34))
    mx.eval(ref(prefill, ca), fus(prefill, cb))
    for L in (2, 3):
        step = mx.random.randint(0, 95, (B, L), key=mx.random.key(35 + L))
        yr, yf = ref(step, ca), fus(step, cb)
        mx.eval(yr, yf)
        assert _near(yf, yr, 0.08)


@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal kernels")
def test_right_padded_batch_cache_not_corrupted_by_fast_store_or_fused_attention():
    """Right-padded BatchKVCache (_right_padding set) must delegate in FusedAttention.__call__ (both under and past
    the indexer budget) and must not mutate in-place inside _fast_store."""
    import mlx.nn as nn
    from mlx_lm.models.cache import BatchKVCache, KVCache
    from locals import qwen4_fast

    args = q.TextArgs(hidden_size=128, num_hidden_layers=1, num_attention_heads=8, num_key_value_heads=2,
                      head_dim=64, indexer_n_heads=4, indexer_kv_heads=1, indexer_head_dim=128,
                      indexer_budget=16, indexer_compress_ratio=4, layer_types=["full_attention"], ple_layer_ids=[])
    mx.random.seed(41)
    attn = q.Attention(args)
    attn.set_dtype(mx.float32)
    nn.quantize(attn, group_size=64, bits=4, class_predicate=lambda p, m: isinstance(m, nn.Linear))
    mx.eval(attn.parameters())
    assert qwen4_fast.fuse_attention(attn)

    # 1. Ragged multi-token batch past budget (picked=True, B=2, L=4 -> rows=8 <= STEP_ROWS=16) with _right_padding set.
    c0, c1, s0, s1 = KVCache(), KVCache(), KVCache(), KVCache()
    x0 = mx.random.normal((1, 21, 128), key=mx.random.key(42))
    x1 = mx.random.normal((1, 18, 128), key=mx.random.key(43))
    mx.eval(attn(x0, c0, s0), attn(x1, c1, s1))
    bc, bs = BatchKVCache.merge([c0, c1]), BatchKVCache.merge([s0, s1])
    # Pre-expand buffer capacity so idx + L <= keys.shape[2] (where the old typo enabled in-place writes).
    pad_step = mx.random.normal((2, 1, 128), key=mx.random.key(44))
    mx.eval(attn(pad_step, bc, bs), q.Attention.__call__(attn, pad_step[0:1], c0, s0), q.Attention.__call__(attn, pad_step[1:2], c1, s1))

    bc.prepare(lengths=[4, 2], right_padding=[0, 2])
    bs.prepare(lengths=[4, 2], right_padding=[0, 2])
    assert bc._right_padding is not None and bs._right_padding is not None

    xb = mx.random.normal((2, 4, 128), key=mx.random.key(45))
    y_bat = attn(xb, bc, bs)
    bc.finalize()
    bs.finalize()
    mx.eval(y_bat, bc.keys, bs.keys, bs.values)
    y0_ref = q.Attention.__call__(attn, xb[0:1], c0, s0)
    y1_ref = q.Attention.__call__(attn, xb[1:2, :2], c1, s1)
    mx.eval(y0_ref, y1_ref)
    assert _near(y_bat[0], y0_ref[0], 1e-4)
    assert _near(y_bat[1, :2], y1_ref[0], 1e-4)

    # Follow-up 1-token decode after finalize must also match unbatched reference (verifies cache state integrity).
    xn = mx.random.normal((2, 1, 128), key=mx.random.key(46))
    yn_bat = attn(xn, bc, bs)
    yn0_ref = q.Attention.__call__(attn, xn[0:1], c0, s0)
    yn1_ref = q.Attention.__call__(attn, xn[1:2], c1, s1)
    mx.eval(yn_bat, yn0_ref, yn1_ref)
    assert _near(yn_bat[0], yn0_ref[0], 1e-4)
    assert _near(yn_bat[1], yn1_ref[0], 1e-4)

    # 2. Direct _fast_store check: when _right_padding is set and capacity has room, update_and_fetch must be called.
    called = [0]
    orig_uaf = bs.update_and_fetch

    def spy_uaf(k, v):
        called[0] += 1
        return orig_uaf(k, v)

    bs.prepare(lengths=[4, 2], right_padding=[0, 2])
    bs.update_and_fetch = spy_uaf
    raw = mx.random.normal((2, 4, 128), key=mx.random.key(47))
    first = [int(bs._idx) - int(p) for p in bs.left_padding.tolist()]
    assert bs._idx + 4 <= bs.keys.shape[2]
    gv = attn._fast_store(raw, bs, first)
    mx.eval(gv)
    assert called[0] == 1, "_fast_store mutated right-padded BatchKVCache in-place instead of calling update_and_fetch"


@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal kernels")
@pytest.mark.parametrize("theta", [1e7, 1e6])
@pytest.mark.parametrize("pos", [1_000_000, 20_000_000])
def test_long_context_rope_precision_in_heads_and_gvals(theta, pos):
    """Double-single Cody-Waite RoPE in _HEADS and _GVALS preserves phase accuracy against FP64 reference at 1M-20M."""
    import math
    from locals import qwen4_fast

    dims, half = 64, 32
    exps = np.arange(0, dims, 2, dtype=np.float64) / dims
    inv_f64 = 1.0 / (np.float64(theta) ** exps)
    cyc = inv_f64 / (2.0 * math.pi)
    cyc_hi = cyc.astype(np.float32)
    cyc_lo = (cyc - cyc_hi.astype(np.float64)).astype(np.float32)
    inv_cyc = mx.array(np.stack([cyc_hi, cyc_lo], axis=0))

    ang_true = (np.float64(pos) * inv_f64) % (2.0 * math.pi)
    ang_true = np.where(ang_true > math.pi, ang_true - 2.0 * math.pi, ang_true)

    w1 = mx.ones((256,), dtype=mx.float32)
    prm = mx.array([0.0], dtype=mx.float32)

    # _HEADS
    x_in = mx.zeros((1, 1024), dtype=mx.float32)
    x_in[0, :half] = 1.0
    k_heads = qwen4_fast._kernel(
        "heads", ["qkv", "ik", "qw", "kw", "iw", "inv", "pos", "prm"], ["queries", "keys", "tail", "iq"], qwen4_fast._HEADS
    )
    q_out, _, _, _ = k_heads(
        inputs=[x_in, x_in, w1, w1, w1[:128], inv_cyc, mx.array([pos], dtype=mx.int32), prm],
        template=[("T", mx.float32), ("H", 1), ("HK", 1), ("DH", 256), ("QKVW", 1024),
                  ("ROT", dims), ("IK", 128), ("IW", 0), ("IH", 0), ("IK_IN_QKV", False)],
        grid=(64, 1, 1), threadgroup=(32, 1, 1),
        output_shapes=[(1, 1, 256), (1, 1, 256), (1,), (1,)], output_dtypes=[mx.float32] * 4,
    )
    mx.eval(q_out)
    scale_q = math.sqrt(256.0 / half)
    ang_q = np.arctan2((np.array(q_out[0, 0, half:dims]) / scale_q).astype(np.float64),
                       (np.array(q_out[0, 0, :half]) / scale_q).astype(np.float64))
    err_q = float(np.max(np.abs((ang_q - ang_true + math.pi) % (2.0 * math.pi) - math.pi)))
    assert err_q < 1e-6, f"_HEADS theta={theta} pos={pos}: err={err_q}"

    # _GVALS (group ends at pos + 3 -> pos_g = pos)
    raw = mx.zeros((1, 4, 128), dtype=mx.float32)
    raw[0, :, :half] = 1.0
    k_gvals = qwen4_fast._kernel(
        "gvals", ["raw", "hist", "ikw", "inv", "prm", "first_a", "meta"], ["out"], qwen4_fast._GVALS
    )
    g_out = k_gvals(
        inputs=[raw, raw, w1[:128], inv_cyc, prm, mx.array([pos], dtype=mx.int32), mx.array([0, 1], dtype=mx.int32)],
        template=[("T", mx.float32), ("IK", 128), ("ROT", dims), ("R", 4), ("L", 4), ("HAS_HIST", False)],
        grid=(32, 1, 4), threadgroup=(32, 1, 1),
        output_shapes=[(1, 1, 4, 128)], output_dtypes=[mx.float32],
    )[0]
    mx.eval(g_out)
    scale_g = math.sqrt(128.0 / half)
    ang_g = np.arctan2((np.array(g_out[0, 0, 3, half:dims]) / scale_g).astype(np.float64),
                       (np.array(g_out[0, 0, 3, :half]) / scale_g).astype(np.float64))
    err_g = float(np.max(np.abs((ang_g - ang_true + math.pi) % (2.0 * math.pi) - math.pi)))
    assert err_g < 1e-6, f"_GVALS theta={theta} pos={pos}: err={err_g}"


@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal kernels")
def test_picked_handles_take_zero_and_large_head_dim():
    """_picked handles take == 0 (both G == 0 and G > 0) without crashing or NaN, and _SPARSE_PASS1 fits within
    Metal threadgroup memory for DH=512 (where the old GH*NSG*DH buffer exceeded 32 KB)."""
    import mlx.nn as nn
    from mlx_lm.models.cache import KVCache
    from locals import qwen4_fast

    # 1. take == 0 (budget < ratio): both via FusedAttention.__call__ (G > 0) and direct _picked with fin == 0 (G == 0).
    args0 = q.TextArgs(hidden_size=128, num_hidden_layers=1, num_attention_heads=8, num_key_value_heads=2,
                       head_dim=64, indexer_n_heads=4, indexer_kv_heads=1, indexer_head_dim=128,
                       indexer_budget=0, indexer_compress_ratio=4, layer_types=["full_attention"], ple_layer_ids=[])
    mx.random.seed(51)
    attn0 = q.Attention(args0)
    nn.quantize(attn0, group_size=64, bits=4, class_predicate=lambda p, m: isinstance(m, nn.Linear))
    mx.eval(attn0.parameters())
    assert qwen4_fast.fuse_attention(attn0)

    c_ref, s_ref, c_fus, s_fus = KVCache(), KVCache(), KVCache(), KVCache()
    xp = mx.random.normal((1, 5, 128), key=mx.random.key(52))
    mx.eval(q.Attention.__call__(attn0, xp, c_ref, s_ref), attn0(xp, c_fus, s_fus))
    # Step at pos=5 (fin=1, unfinished tail [4, 5]): matches reference attention over [4, 5].
    x5 = mx.random.normal((1, 1, 128), key=mx.random.key(53))
    y_ref = q.Attention.__call__(attn0, x5, c_ref, s_ref)
    y_fus = attn0(x5, c_fus, s_fus)
    mx.eval(y_ref, y_fus)
    assert _near(y_fus, y_ref, 1e-4)

    # Step at pos=7 (fin=2, group just finished -> empty unfinished tail, take=0): must be finite zeros (no NaN).
    x67 = mx.random.normal((1, 2, 128), key=mx.random.key(54))
    y67 = attn0(x67, c_fus, s_fus)
    mx.eval(y67)
    assert bool(mx.all(mx.isfinite(y67))) and float(mx.abs(y67[:, 1]).max()) == 0.0

    # Direct _picked call with take == 0 and fin == 0 (G == 0): must not crash on argpartition(kth=-1) or 0-grid _SCORE.
    q_d = mx.random.normal((1, 8, 64), key=mx.random.key(55))
    qkv_d = mx.random.normal((1, (2 * 8 + 2 * 2) * 64), key=mx.random.key(56))
    iq_d = mx.random.normal((1, 4, 128), key=mx.random.key(57))
    out_g0 = attn0._picked(q_d, qkv_d, c_fus, s_fus, iq_d, [[0, 0, 2, 0]])
    mx.eval(out_g0)
    assert out_g0.shape == (1, 8 * 64) and bool(mx.all(mx.isfinite(out_g0)))

    # 2. DH=512 with GH=4, NSG=4: reused TG buffer (8 KB) succeeds and matches reference Attention.
    args512 = q.TextArgs(hidden_size=128, num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=1,
                         head_dim=512, indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=128,
                         indexer_budget=8, indexer_compress_ratio=4, layer_types=["full_attention"], ple_layer_ids=[])
    mx.random.seed(58)
    attn512 = q.Attention(args512)
    nn.quantize(attn512, group_size=64, bits=4, class_predicate=lambda p, m: isinstance(m, nn.Linear))
    mx.eval(attn512.parameters())
    assert qwen4_fast.fuse_attention(attn512)
    c_r, s_r, c_f, s_f = KVCache(), KVCache(), KVCache(), KVCache()
    xp512 = mx.random.normal((1, 14, 128), key=mx.random.key(59))
    mx.eval(q.Attention.__call__(attn512, xp512, c_r, s_r), attn512(xp512, c_f, s_f))
    xd512 = mx.random.normal((1, 2, 128), key=mx.random.key(60))
    yr512 = q.Attention.__call__(attn512, xd512, c_r, s_r)
    yf512 = attn512(xd512, c_f, s_f)
    mx.eval(yr512, yf512)
    assert _near(yf512, yr512, 1e-4)
