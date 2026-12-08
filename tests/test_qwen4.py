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
    stop_idx = next(i for i in range(5, len(plain)) if plain[i] not in plain[:i])
    assert qwen4_draft.write(m, head, prompt, max_tokens=30, drafts=3, stop=[plain[stop_idx]]).tokens == plain[: stop_idx + 1]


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


def test_safetensors_ngram_table_matches_mlx_dequantize(tmp_path):
    """SafetensorsNgramTable reads 4-bit group-32 affine shards via preadv and matches mx.dequantize."""
    import json

    mx.random.seed(7)
    rows_per_shard, dim = 40, 64
    prefix = "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards."
    tensors_a, tensors_b, ref_rows, quant = {}, {}, [], {}
    for sid, target in ((0, tensors_a), (1, tensors_b)):
        w = mx.random.normal((rows_per_shard, dim)).astype(mx.bfloat16)
        wq, sc, bi = mx.quantize(w, group_size=32, bits=4)
        mx.eval(wq, sc, bi)
        ref_rows.append(np.array(mx.dequantize(wq, sc, bi, group_size=32, bits=4, dtype=mx.float32)))
        target[f"{prefix}{sid}.weight"] = wq
        target[f"{prefix}{sid}.scales"] = sc
        target[f"{prefix}{sid}.biases"] = bi
        quant[f"{prefix}{sid}"] = {"bits": 4, "group_size": 32, "mode": "affine"}
    mx.save_safetensors(str(tmp_path / "model-00001-of-00002.safetensors"), tensors_a)
    mx.save_safetensors(str(tmp_path / "model-00002-of-00002.safetensors"), tensors_b)
    wmap = dict.fromkeys(tensors_a, "model-00001-of-00002.safetensors")
    wmap.update(dict.fromkeys(tensors_b, "model-00002-of-00002.safetensors"))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wmap}))
    table = q.SafetensorsNgramTable(tmp_path, quant, weight_scale=0.5)
    table.KEEP = 16
    ref = np.concatenate(ref_rows, axis=0) * 0.5
    rs = np.random.RandomState(2)
    for shape in ((1, 3, 4), (2, 10, 8)):
        ids = rs.randint(0, rows_per_shard * 2, shape)
        got = table.rows(ids)
        want = ref[ids.reshape(-1)].reshape(*shape, dim)
        assert np.allclose(got, want, rtol=1e-2, atol=5e-3) and len(table.seen) <= 16
        assert mx.array_equal(mx.array(got).astype(mx.bfloat16), mx.array(want).astype(mx.bfloat16))


def test_load_draft_from_index_with_mixed_quant(tmp_path):
    """load_draft falls back to model.safetensors.index.json and mixes unquantized gate with quantized layers."""
    import json

    import mlx.nn as nn

    mx.random.seed(11)
    args = q.TextArgs(**ARGS)
    m = q.TextModel(args)
    d = q.Draft(args)
    qspec = {"group_size": 32, "bits": 4, "mode": "affine"}
    per_tensor = {}

    def pick(path, mod):
        if not hasattr(mod, "to_quantized") or path.endswith("mlp.gate") or mod.weight.shape[-1] % 32:
            return False
        if "shared_expert." in path:
            spec = {"group_size": 32, "bits": 8, "mode": "affine"}
            per_tensor["mtp." + path] = spec
            return spec
        return qspec

    nn.quantize(d, class_predicate=pick)
    mx.eval(d.parameters())
    from mlx.utils import tree_flatten

    weights = {"mtp." + k: v for k, v in tree_flatten(d.parameters())}
    weights["other.dummy"] = mx.zeros((2,), dtype=mx.bfloat16)
    mx.save_safetensors(str(tmp_path / "model-00001-of-00001.safetensors"), weights)
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(weights, "model-00001-of-00001.safetensors")})
    )
    (tmp_path / "config.json").write_text(json.dumps({"quantization": {**qspec, **per_tensor}}))
    loaded = q.load_draft(m, tmp_path)
    assert loaded is not None
    assert isinstance(loaded.layers[0].mlp.gate, nn.Linear)
    assert isinstance(loaded.layers[0].mlp.shared_expert.gate_proj, nn.QuantizedLinear)
    assert loaded.layers[0].mlp.shared_expert.gate_proj.bits == 8


def test_fuse_moe_mixed_unquantized_router_matches_plain():
    """FusedMoe matches plain Qwen3NextSparseMoeBlock when gate is unquantized nn.Linear and shared_expert_gate is 8-bit."""
    import mlx.nn as nn

    from locals import qwen4_fast

    def make_model():
        mx.random.seed(19)
        m = q.TextModel(q.TextArgs(**{**ARGS, "hidden_size": 64, "head_dim": 64, "linear_key_head_dim": 64,
                                      "linear_value_head_dim": 64, "moe_intermediate_size": 64,
                                      "shared_expert_intermediate_size": 64, "num_experts": 32,
                                      "num_experts_per_tok": 4, "hc_lowrank": 64, "ple_layer_ids": []}))
        qspec = {"group_size": 64, "bits": 4, "mode": "affine"}

        def pick(path, mod):
            if not hasattr(mod, "to_quantized") or path.endswith(".mlp.gate"):
                return False
            if path.endswith(".mlp.shared_expert_gate"):
                return {"group_size": 64, "bits": 8, "mode": "affine"}
            return qspec

        m.set_dtype(mx.bfloat16)
        nn.quantize(m, class_predicate=pick)
        mx.eval(m.parameters())
        return m

    ref, fused = make_model(), make_model()
    assert qwen4_fast.fuse(fused) == len(fused.layers)
    assert all(type(lyr).__name__ == "FusedQwen4Layer" for lyr in fused.layers)
    assert isinstance(fused.layers[0].mlp.route_proj, nn.Linear)
    x = mx.random.normal((1, 256), key=mx.random.key(5)).astype(mx.bfloat16)
    r_x, r_w = ref.layers[0].mlp_hyper_connection(x[None])
    ref_out = ref.layers[0].mlp_hyper_connection.put(x[None], ref.layers[0].mlp(r_x), r_w)
    f_x, f_w = fused.layers[0].mlp_hyper_connection(x[None])
    fused_out = fused.layers[0].mlp.into(f_x, x[None], f_w, fused.layers[0].mlp_hyper_connection.n)
    assert fused_out is not None
    assert float(mx.abs(ref_out - fused_out).max()) < 1e-2

@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal kernels")
def test_logits_top1_prob_batched_and_unrolled_zero_cow_mtp_draft():
    from locals import qwen4_fast

    for M in (1, 4):
        for dt in (mx.bfloat16, mx.float32):
            logits = mx.random.normal((M, 4103), key=mx.random.key(340 + M)).astype(dt)
            tok, p = qwen4_fast.logits_top1_prob(logits)
            f = logits.astype(mx.float32)
            want_tok = mx.argmax(f, axis=-1, keepdims=True).astype(mx.int32)
            want_p = mx.exp(mx.max(f, axis=-1) - mx.logsumexp(f, axis=-1))
            mx.eval(tok, p, want_tok, want_p)
            assert tok.tolist() == want_tok.tolist()
            assert float(mx.max(mx.abs(p - want_p)).item()) < 1e-4

    m = _built(mx.bfloat16, fused=False, seed=34)
    d = q.Draft(m.args)
    d.set_dtype(mx.bfloat16)
    mx.eval(d.parameters())
    qwen4_fast.fuse(m)
    qwen4_fast.bind_draft(m, head=d)
    cache = m.make_cache()
    mx.eval(m(mx.array([[4, 9, 15, 22, 31]], dtype=mx.int32), cache))
    tail = cache[-d.cache_entries:]
    t_loop, p_loop = d.draft(12, tail, count=2, min_p1=0.0, min_cum=0.0, unroll=False)
    t_unrl, p_unrl = d.draft(12, tail, count=2, min_p1=0.0, min_cum=0.0, unroll=True)
    mx.eval(t_loop, p_loop, t_unrl, p_unrl)
    assert t_loop.tolist() == t_unrl.tolist()
    assert float(mx.max(mx.abs(p_loop - p_unrl)).item()) < 1e-4
