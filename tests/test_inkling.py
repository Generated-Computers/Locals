"""Thinking Machines' Inkling 2 Mini (locals/models/inkling2_loop.py, locals/inkling.py) on small random models."""

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx.utils import tree_flatten, tree_unflatten

from locals import inkling
from locals.models import inkling2_loop as ink

TEXT = dict(hidden_size=64, num_hidden_layers=8, vocab_size=128, unpadded_vocab_size=120, num_attention_heads=4,
            num_key_value_heads=2, head_dim=16, swa_num_attention_heads=4, swa_num_key_value_heads=2, swa_head_dim=16,
            sliding_window_size=8, local_layer_ids=[0, 1, 2, 3, 4, 6], d_rel=4, rel_extent=8, log_scaling_n_floor=4,
            log_scaling_alpha=0.1, rms_norm_eps=1e-6, qk_l2_clip_threshold=3.0, rel_l2_clip_threshold=2.0,
            sconv_kernel_size=4, n_layers_per_attn_res_block=3, n_routed_experts=4, num_experts_per_tok=2,
            intermediate_size=64, mlp_gate_softcap=4.0, mlp_up_softcap=25.0, route_scale=2.0, final_logit_softcapping=30.0)
LOOP = dict(core_start=3, core_end=6, num_passes=3, gate_rank=8, is_varloop=False)


DRAFT = dict(hidden_size=TEXT["hidden_size"], num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
             intermediate_size=48, rms_norm_eps=1e-6, rope_theta=1e4, local_layer_ids=[0, 2], sliding_window_size=8,
             block_size=8, markov_rank=8, markov_head_type="rnn_hidden", target_layer_ids=[2, 6, 11, 14])


def _model(loop: bool = True, seed: int = 0, experts: str = "", fused: bool = False, draft: bool = False,
           adapter: bool = False) -> ink.Model:
    """A random model in float32. ``experts``: "q" has them quantized as the release (NVFP4 with a scale an expert,
    MXFP8 in the last layer). The router's bias picks the experts, a different pair a layer: with random weights two
    scores are often a rounding apart, and a path that rounds differently would pick another."""
    mx.random.seed(seed)
    config = {"model_type": "inkling2_loop", "text_config": {**TEXT, **({"loop_config": LOOP} if loop else {})},
              **({"draft_config": DRAFT} if draft else {}), **({"adapter": {"kind": "direction"}} if adapter else {})}
    m = ink.Model(ink.ModelArgs.from_dict(config))
    weights = []
    for k, v in tree_flatten(m.parameters()):
        if k.endswith(("norm.weight", "l2_clip.scale")):
            v = 1 + 0.1 * mx.random.normal(v.shape)
        elif k.endswith(".mlp.ablate"):  # (a unit direction, each layer its own)
            v = mx.random.normal(v.shape)
            v = v / mx.linalg.norm(v)
        elif k.endswith("e_score_correction_bias"):
            v = mx.array([(i * 7 + len(k)) % 4 * 10.0 for i in range(4)])
        else:
            v = mx.random.normal(v.shape) * (v.shape[-1] if v.ndim > 1 else 16) ** -0.5
        weights.append((k, v))
    m.update(tree_unflatten(weights))
    if experts:
        def predicate(path, module):
            if ".mlp.experts." not in path:
                return False
            if ".layers.7." in path:
                return {"group_size": 32, "bits": 8, "mode": "mxfp8"}
            return {"group_size": 16, "bits": 4, "mode": "nvfp4", "global_scale": True}

        nn.quantize(m, class_predicate=predicate)
    if "a" in experts:  # attention's projections 8-bit, as in a build (the kernels read those of one input as one matrix)
        nn.quantize(m, group_size=64, bits=8, class_predicate=lambda p, mod: p.endswith(
            tuple(f"self_attn.{n}_proj" for n in ("q", "k", "v", "r", "o", "gate"))) and isinstance(mod, nn.Linear))
    mx.eval(m.parameters())
    if fused:
        assert inkling.fuse(m) == 8
    return m


def _close(a, b, tol=1e-4):
    return float(mx.abs(a - b)[..., :120].max()) <= tol * (1 + float(mx.abs(b)[..., :120].max()))


def test_register_puts_inkling_where_mlx_lm_imports_models():
    import sys

    from locals.models import register

    register()
    assert sys.modules["mlx_lm.models.inkling2_loop"].Model is ink.Model


@pytest.mark.parametrize("loop", [False, True])
@pytest.mark.parametrize("experts", ["", "q"])
def test_a_cache_continues_a_text_as_one_pass_does(loop, experts):
    """Chunks, then tokens one at a time, past the window (8), the convolutions' width (4) and the position where
    a global layer's queries start to scale (4); 48 visits' worth of caches in the looped model's 14."""
    m = _model(loop, experts=experts)
    toks = mx.random.randint(0, 120, (2, 24), key=mx.random.key(3))
    full = m(toks)
    assert full.shape == (2, 24, 128) and bool((full[..., 120:] == ink.SHUT_OUT).all())  # the padded vocabulary
    cache = m.make_cache()
    assert len(cache) == 2 * (14 if loop else 8)
    assert [type(c).__name__ for c in cache[:2]] == ["RotatingKVCache", "ArraysCache"]
    got = [m(toks[:, :6], cache=cache), m(toks[:, 6:11], cache=cache)] + [m(toks[:, i:i + 1], cache=cache) for i in range(11, 24)]
    assert _close(mx.concatenate(got, axis=1), full)


@pytest.mark.parametrize("loop", [False, True])
@pytest.mark.parametrize("experts", ["", "q", "qa"])
@pytest.mark.parametrize("rows", [1, 2])
def test_a_step_in_kernels_is_the_reference_step(loop, experts, rows):
    """One token a row through inkling.py's kernels, from the reference's cache of a prompt: the reference's logits,
    step after step (the window going round, a global layer past its floor), and a cache the reference continues."""
    ref, fused = _model(loop, experts=experts), _model(loop, experts=experts, fused=True)
    toks = mx.random.randint(0, 120, (rows, 26), key=mx.random.key(5))
    a, b = ref.make_cache(), fused.make_cache()
    assert _close(fused(toks[:, :5], cache=b), ref(toks[:, :5], cache=a))
    for i in range(5, 22):
        assert _close(fused(toks[:, i:i + 1], cache=b), ref(toks[:, i:i + 1], cache=a)), i
    assert _close(ref(toks[:, 22:], cache=b), ref(toks[:, 22:], cache=a))  # the reference, on the kernels' cache


@pytest.mark.parametrize("fused", [False, True])
def test_batch_rows_decode_as_alone_with_and_without_padding(fused):
    """Several requests at once: rows of different lengths merged into one batch (the shorter left-padded, its
    window not yet full) decode as each alone; then the longer leaves and the other goes on."""
    m = _model(seed=4, experts="q", fused=fused)
    seqs = [[int(t) for t in mx.random.randint(0, 120, (n,), key=mx.random.key(40 + n)).tolist()] for n in (19, 5)]
    steps = [3, 77, 101, 9, 55, 18, 6]

    def prompt(s):
        c = m.make_cache()
        mx.eval(m(mx.array([s]), cache=c))
        return c

    refs = []
    for s in seqs:
        c = prompt(s)
        refs.append([m(mx.array([[t]]), cache=c)[0, -1] for t in steps])
    rows = [prompt(s) for s in seqs]
    batch = [rows[0][i].merge([r[i] for r in rows]) for i in range(len(rows[0]))]
    assert [type(c).__name__ for c in batch[:2]] == ["BatchRotatingKVCache", "ArraysCache"]
    for i in range(4):
        out = m(mx.array([[steps[i]], [steps[i]]]), cache=batch)[:, -1]
        assert _close(out[0], refs[0][i]) and _close(out[1], refs[1][i]), i
    for c in batch:
        c.filter(mx.array([1]))
    for i in range(4, 7):
        assert _close(m(mx.array([[steps[i]]]), cache=batch)[0, -1], refs[1][i]), i


@pytest.mark.parametrize("window", [0, 6])
def test_attentions_weights_in_one_kernel_are_the_references(window):
    """ink.attend with inkling.soft: the bias by distance, the mask (later keys, keys past the window, a shorter
    row's padding) and the softmax with its sink in one pass over the scores, for rows at their own positions."""
    mx.random.seed(21)
    B, Hq, Hkv, L, S, D, R = 2, 4, 2, 5, 13, 16, 8
    q, k, v = mx.random.normal((B, Hq, L, D)), mx.random.normal((B, Hkv, S, D)), mx.random.normal((B, Hkv, S, D))
    bias, sinks = mx.random.normal((B, L, Hq, R)), mx.random.normal((B, L, Hq))
    end = mx.array([40, 9])  # (the second row holds 9 tokens: its first 4 keys are padding)
    q_pos, k_pos = (end - L)[:, None] + mx.arange(L), (end - S)[:, None] + mx.arange(S)
    want = ink.attend(q, k, v, bias, sinks, scale=0.25, window=window, q_pos=q_pos, k_pos=k_pos)
    got = ink.attend(q, k, v, bias, sinks, scale=0.25, window=window, q_pos=q_pos, k_pos=k_pos, soft=inkling.soft)
    assert _close(got, want, 1e-5)
    one = ink.attend(q[:1], k[:1], v[:1], bias[:1], sinks[:1], scale=0.25, window=window, q_pos=mx.arange(35, 40),
                     k_pos=mx.arange(27, 40), soft=inkling.soft)
    assert _close(one, want[:1], 1e-5)


@pytest.mark.parametrize("fused", [False, True])
def test_a_long_chunk_in_blocks_of_queries_is_the_chunk_at_once(fused, monkeypatch):
    """A sliding layer scores a long chunk a block of queries at a time, over the keys that block sees, and a long
    pass is evaluated a visit at a time: the states are those of the chunk scored and evaluated at once."""
    m = _model(seed=4, experts="q", fused=fused)
    tokens = mx.random.randint(0, 120, (1, 60), key=mx.random.key(9))

    def read(block, each):
        monkeypatch.setattr(ink, "QUERY_BLOCK", block)
        monkeypatch.setattr(ink, "EVAL_TOKENS", each)
        cache = m.make_cache()
        return mx.concatenate([m.model(tokens[:, :11], cache), m.model(tokens[:, 11:49], cache), m.model(tokens[:, 49:], cache)], axis=1)

    want = read(1 << 20, 1 << 20)
    for block in (4, 7, 16):
        assert _close(read(block, 8), want)


def test_route_picks_the_references_experts():
    mx.random.seed(2)
    x = mx.random.normal((5, 64))
    w, bias = mx.random.normal((16, 64)) * 0.3, mx.random.normal((16,)) * 0.1
    scores = mx.sigmoid(x @ w.T)
    want = mx.argsort(-(scores + bias), axis=-1)[:, :4]
    inds, weights = inkling.route(x, w, bias, 4, 8.0)
    assert inds.tolist() == want.tolist()  # the highest first
    picked = mx.take_along_axis(scores, want, axis=-1)
    assert float(mx.abs(weights - picked / picked.sum(axis=-1, keepdims=True) * 8.0).max()) < 1e-5


def test_attend_reads_a_window_written_round_and_round():
    """The kernel's attention over a ring whose newest key is in the middle, with rows of different numbers of real
    keys, against the reference's attention over the same keys in order."""
    mx.random.seed(6)
    M, H, KV, hd, S, R = 2, 4, 2, 16, 24, 32
    q, keys, values = mx.random.normal((M, H, hd)), mx.random.normal((M, KV, S, hd)), mx.random.normal((M, KV, S, hd))
    bias, sinks, gate = mx.random.normal((M, H, R)), mx.random.normal((M, H)), mx.random.normal((M, H * hd))
    idx, counts = 9, mx.array([24, 13], dtype=mx.int32)
    got = inkling.attend(q, keys, values, bias, sinks, gate, idx, counts, hd**-0.5)
    order = [(idx + i) % S for i in range(S)]  # oldest first
    k_pos = mx.stack([mx.arange(S) - (S - n) for n in (24, 13)])  # (a padded row's first keys are before its text)
    q_pos = mx.array([[23], [12]])
    want = ink.attend(q[:, :, None], keys[:, :, order], values[:, :, order], bias[:, None], sinks[:, None], scale=hd**-0.5,
                      window=S, q_pos=q_pos, k_pos=k_pos)
    want = want.reshape(M, -1) * mx.sigmoid(gate)
    assert float(mx.abs(got - want).max()) < 1e-5


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
def test_a_pass_past_the_window_in_mlxs_kernel_is_the_references(dtype, monkeypatch):
    """inkling.attend_past against the reference's attention in float32: passes of 1 to 16 queries, 4 and 3 a call
    of MLX's kernel, over the pass's own keys alone, over fewer keys than the bias reaches (8) and over many more.
    In float32 it is the reference's. In bfloat16 the mask holds the bias less a sink's difference, rounded again
    to the 8 bits the bias already has: 1.2e-2 at most here, where the reference's own pass is within 2e-3."""
    f = lambda x: x.astype(mx.float32)
    Hq, Hkv, D, R = 4, 2, 16, 8
    worst = 0.0
    for a_call in (4, 3):
        monkeypatch.setattr(inkling, "PAST_QUERIES", a_call)
        for L in (1, 2, 4, 5, 9, 16):
            for S in sorted({L, max(L, 12), 23, 130, 400}):
                mx.random.seed(31 + S + L)
                q, k, v = mx.random.normal((1, Hq, L, D)), mx.random.normal((1, Hkv, S, D)), mx.random.normal((1, Hkv, S, D))
                bias, sinks = mx.random.normal((L, Hq, R)), mx.random.normal((L, Hq)) * 2
                q, k, v, bias, sinks = (x.astype(dtype) for x in (q, k, v, bias, sinks))
                want = ink.attend(f(q), f(k), f(v), f(bias)[None], f(sinks)[None], scale=0.25, window=0,
                                  q_pos=mx.arange(S - L, S), k_pos=mx.arange(S))
                got = inkling.attend_past(q, k, v, bias, sinks, 0.25)
                assert got.shape == (1, L, Hq, D) and got.dtype == dtype
                worst = max(worst, float(mx.abs(f(got) - want).max()) / (1 + float(mx.abs(want).max())))
    assert worst <= (1e-5 if dtype == mx.float32 else 2e-2), worst


def test_sanitize_takes_the_releases_names_and_its_experts():
    """The release's layout: experts as bytes of 4-bit pairs with an amax and a denominator each, conv taps as
    (C, 1, K), the loop's queries in two tables, the routers in bfloat16."""
    m = _model(experts="q")
    weights = dict(tree_flatten(m.parameters()))
    release = {}
    for k, v in weights.items():
        k = k.replace("model.language_model.", "model.llm.")
        if k.endswith(".message_input.query"):
            release["model.llm.middle_cycle_cross_pass_queries"] = mx.concatenate([v[:, :1], v[:, 3:]], axis=1).flatten(0, 1)
            release["model.llm.middle_cycle_cross_pass_kv_queries"] = v[:, 1:3].flatten(0, 1)
        elif ".mlp.experts." in k:
            base, param = k.rsplit(".", 1)
            name = base.replace("gate_up_proj", "w13_weight").replace("down_proj", "w2_weight")
            if param == "weight":
                release[name] = v.view(mx.uint8)
            elif param == "scales":
                release[name + "_scale"] = v
            else:
                release[name + "_amax"], release[name + "_outer_scale_denominator"] = v * 7.5 / 2688.0, mx.array([7.5])
        elif k.endswith("conv1d.weight"):
            release[k.replace("self_attn.", "attn.").replace("post_attention_convolution", "attn_sconv")
                    .replace("post_mlp_convolution", "mlp_sconv").replace(".conv1d.weight", ".weight")] = v.swapaxes(1, 2)
        elif k.endswith("mlp.gate.weight"):
            release[k] = v.astype(mx.bfloat16)
        elif k == "lm_head.weight":
            release["model.llm.unembed.weight"] = v
        else:
            release[k] = v
    release["model.visual.proj_out.weight"] = mx.zeros((4, 4))  # text only: left out
    fresh = ink.Model(m.args)
    got = fresh.sanitize(release)
    renamed = {k for k in got if k.startswith("model.llm.")}
    assert not renamed or all(".self_attn." not in k for k in renamed)
    for k in ("model.language_model.message_input.query", "model.language_model.layers.0.mlp.experts.gate_up_proj.global_scale",
              "model.language_model.layers.0.post_mlp_convolution.conv1d.weight"):
        assert float(mx.abs(got[k].astype(mx.float32) - weights[k].astype(mx.float32)).max()) < 1e-6, k
    assert got["model.language_model.layers.1.mlp.gate.weight"].dtype == mx.float32
    assert got["model.language_model.layers.0.mlp.experts.gate_up_proj.weight"].dtype == mx.uint32
    experts = fresh.model.language_model.layers
    assert (experts[0].mlp.experts.gate_up_proj.mode, experts[7].mlp.experts.down_proj.mode) == ("nvfp4", "mxfp8")
    assert not any(k.startswith("model.visual") for k in got)


def test_the_converters_nvfp4_is_read_back_by_mlx_and_loses_less():
    from locals.convert_inkling import nvfp4

    mx.random.seed(8)
    w = mx.random.normal((48, 64)) * 0.03
    packed, scales, g, rel = nvfp4(w)
    back = mx.dequantize(packed, scales, None, group_size=16, bits=4, mode="nvfp4", global_scale=g, dtype=mx.float32)
    mine = float(mx.sqrt(mx.square(back - w).sum() / mx.square(w).sum()))
    assert abs(mine - float(rel)) < 1e-5
    q, s, *_ = mx.quantize(w, 16, 4, mode="nvfp4", global_scale=g)
    stock = mx.dequantize(q, s, None, group_size=16, bits=4, mode="nvfp4", global_scale=g, dtype=mx.float32)
    assert mine < float(mx.sqrt(mx.square(stock - w).sum() / mx.square(w).sum()))


def test_head_logits_are_the_models_own():
    """The engines call the body and the output layer apart (kernels.head_logits): softcapped, the padded
    vocabulary shut out, as the model's own forward."""
    from locals import kernels

    m = _model()
    toks = mx.array([[5, 9, 33, 70]])
    assert _close(kernels.head_logits(m, m.model(toks)), m(toks), 1e-5)
    assert m.model.embed_tokens.weight.shape[0] == 128
    assert _close(m.model(None, None, m.model.embed_tokens(toks)), m.model(toks), 1e-6)  # (the embedding with its norm)


# --- its replies: messages back to back (locals/formats.py, Inkling) --------------------------------------------------

REPLY = ("<|message_model|><|content_thinking|>Need the weather.<|end_message|><|message_model|><|content_text|>Let me check.<|end_message|>"
         '<|message_model|>get_weather<|content_invoke_tool_json|>{"name":"get_weather","args":{"city":"Paris"}}<|end_message|>')
WEATHER = [{"type": "function", "function": {"name": "get_weather", "parameters": {
    "type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]


def test_a_reply_is_its_reasoning_its_text_and_its_calls():
    import json
    import re

    from locals import formats, oai

    fmt = formats.detect_from_template("... <|content_invoke_tool_json|> ... reasoning_effort ...")
    assert fmt.name == "inkling"
    reasoning, content, calls = oai.parse_reply(REPLY, WEATHER, fmt)
    assert (reasoning, content) == ("Need the weather.", "Let me check.")
    assert [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in calls] == [("get_weather", {"city": "Paris"})]
    assert oai.parse_reply("<|message_model|><|content_text|>Paris.<|end_message|>", None, fmt) == ("", "Paris.", [])
    rx = fmt.reply_regex(["get_weather", "other"])
    assert re.fullmatch(rx, REPLY) and re.fullmatch(rx, "<|message_model|><|content_text|>Paris.<|end_message|>")
    assert not re.fullmatch(rx, "Paris.")  # text is a message too
    assert fmt.count_complete(REPLY) == 1 and fmt.cut_after(REPLY + REPLY[REPLY.index("<|message_model|>get"):], 1) == REPLY


def test_a_reply_cut_to_its_message_header_is_empty_not_the_marker():
    """A turn ended at the message marker itself (a max_tokens of one) is no text at all.

    The marker was the reply's whole content then, shown raw to the client under a length stop.
    """
    from locals import formats, oai

    fmt = formats.FORMATS["inkling"]
    # with tools offered (parse_reply) and without (server.py's no-tools path takes split() too)
    assert oai.parse_reply("<|message_model|>", WEATHER, fmt) == ("", "", [])
    assert oai.parse_reply("<|message_model|>", None, fmt) == ("", "", [])
    assert fmt.split("<|message_model|>")[0] == ""
    # a header the model wrote before its text without the content marker, cut or careless
    assert fmt.split("<|message_model|>Paris.")[0] == "Paris."
    # and a stream, which holds the header back: nothing is shown, nothing flushed at its end
    stream = oai.ReplyStream(False, fmt, calls=False)
    assert stream.feed("<|message_model|>") == []
    assert stream.unsent("") == ""


@pytest.mark.parametrize("calls", [True, False])
def test_a_stream_shows_the_text_without_its_markers(calls):
    import re

    from locals import formats, oai

    stream, text, out = oai.ReplyStream(False, formats.FORMATS["inkling"], calls=calls), "", []
    for piece in re.findall(r"<\|[a-z_]+\|>|[^<]+", REPLY[: REPLY.index("<|message_model|>get")]):
        text += piece
        out += stream.feed(text)
    assert out == [("reasoning", "Need the weather."), ("content", "Let me check.")]


def test_a_turns_calls_go_to_the_template_as_objects():
    """Inkling's template raises on OpenAI's JSON-string arguments."""
    from locals import formats

    msgs = [{"role": "user", "content": "x"}, {"role": "assistant", "content": "", "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}]}]
    out, tools = formats.FORMATS["inkling"].prepare(msgs, WEATHER)
    assert out[1]["tool_calls"][0]["function"]["arguments"] == {"city": "Paris"} and tools == WEATHER
    assert msgs[1]["tool_calls"][0]["function"]["arguments"] == '{"city": "Paris"}'  # (the request's own left as it was)


def test_a_grammar_writes_inklings_markers_as_their_tokens():
    """Spelled letter by letter (special tokens are no text to a grammar unless listed), the model lost the thread:
    after a tool result it called the tool again."""
    from locals.vocab import FORMAT_TOKENS

    assert {"<|message_model|>", "<|end_message|>", "<|content_thinking|>", "<|content_text|>",
            "<|content_invoke_tool_json|>"} <= FORMAT_TOKENS


# --- one request alone: spans in one pass, drafts taken back (hybrid_batch._solo) -------------------------------------

def _batch_of_one(m, prompt):
    c = m.make_cache()
    mx.eval(m(mx.array([prompt]), cache=c))
    return [x.merge([x]) for x in c]


@pytest.mark.parametrize("fused", [False, True])
def test_a_span_in_one_pass_is_its_tokens_one_at_a_time(fused):
    """A forced span (a tool call's syntax) goes in one pass over the batch-of-one caches, windows past their size:
    the logits of one-token steps, and the caches they leave."""
    m = _model(seed=9, experts="q", fused=fused)
    prompt = [int(t) for t in mx.random.randint(0, 120, (14,), key=mx.random.key(3)).tolist()]
    span = [11, 100, 23, 7, 7, 60, 3]
    drip, one = _batch_of_one(m, prompt), _batch_of_one(m, prompt)
    ref = mx.concatenate([m(mx.array([[t]]), cache=drip)[:, -1] for t in span])
    assert _close(m(mx.array([span]), cache=one)[0], ref)
    for t in (5, 99, 30):
        assert _close(m(mx.array([[t]]), cache=one)[0, -1], m(mx.array([[t]]), cache=drip)[0, -1])


@pytest.mark.parametrize("n", [2, 7, 16, 17])
def test_a_pass_past_the_kernels_window_is_the_references(n, monkeypatch):
    """One text's tokens in one pass once the global layers hold more keys than attend() takes (128 for these
    heads): up to PAST_MAX tokens their attention is MLX's kernel a few queries a call (inkling.attend_past), and the
    pass gives the logits of the reference's pass it replaces (LOCALS_INKLING_PAST=0) and of one-token steps, and
    leaves a cache they go on from. A longer pass is the reference's as before."""
    m = _model(seed=9, experts="q", fused=True)
    prompt = [int(t) for t in mx.random.randint(0, 120, (150,), key=mx.random.key(3)).tolist()]
    span = [int(t) for t in mx.random.randint(0, 120, (n,), key=mx.random.key(4)).tolist()]
    taken, real = [], inkling.attend_past
    monkeypatch.setattr(inkling, "attend_past", lambda q, *rest: taken.append(q.shape[2]) or real(q, *rest))
    new, old, drip = _batch_of_one(m, prompt), _batch_of_one(m, prompt), _batch_of_one(m, prompt)
    got = m(mx.array([span]), cache=new)[0]
    mx.eval(got)
    assert taken == ([n] * 4 if n <= inkling.PAST_MAX else [])  # (the two global layers' four visits)
    monkeypatch.setattr(inkling, "PAST", False)
    assert _close(got, m(mx.array([span]), cache=old)[0])
    assert len(taken) == (4 if n <= inkling.PAST_MAX else 0)
    assert _close(got, mx.concatenate([m(mx.array([[t]]), cache=drip)[:, -1] for t in span]))
    for t in (5, 99, 30):
        want = m(mx.array([[t]]), cache=drip)[0, -1]
        assert _close(m(mx.array([[t]]), cache=new)[0, -1], want) and _close(m(mx.array([[t]]), cache=old)[0, -1], want)


@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("prompt_len", [3, 14, 150])
def test_a_drafts_end_is_taken_back(fused, prompt_len):
    """A pass feeds a token and a draft after it; the model confirms part of the draft and the rest is taken back
    (inkling.rewind): what follows is as if the rest had never been fed, in a window not yet full, in a full one
    and with the global layers past the kernel's window (150 tokens: inkling.attend_past)."""
    from mlx_lm.models.cache import ArraysCache

    from locals.hybrid_batch import HybridBatchEngine

    m = _model(seed=10, experts="q", fused=fused)
    prompt = [int(t) for t in mx.random.randint(0, 120, (prompt_len,), key=mx.random.key(6)).tolist()]
    fed, dropped, after = [42, 8, 77], [19, 3, 101], [64, 5, 90, 12]
    want, got = _batch_of_one(m, prompt), _batch_of_one(m, prompt)
    mx.eval(m(mx.array([fed]), cache=want))
    eng = HybridBatchEngine.__new__(HybridBatchEngine)
    eng.lm = m
    assert eng._inkling() and eng._solo_drafts_ok(got)
    for c in got:
        if isinstance(c, ArraysCache):
            c.want_states = True
    mx.eval(m(mx.array([fed + dropped]), cache=got))
    eng._solo_rewind(got, len(dropped))
    for c in got:
        if isinstance(c, ArraysCache):
            c.want_states = False
    for t in after:
        assert _close(m(mx.array([[t]]), cache=got)[0, -1], m(mx.array([[t]]), cache=want)[0, -1]), t
    assert _close(m(mx.array([after]), cache=got)[0], m(mx.array([after]), cache=want)[0])  # (and a span after it)


def test_a_forced_marker_is_fed_as_its_token(monkeypatch):
    """A format's control token that the tokenizer marks special is one piece of a forced span, not its letters:
    Inkling's "<|message_model|>" forced letter by letter no longer read as the start of a message, and the model
    wrote its tool call again and again. With Qwen's tokenizer (the one the fast tests have) and one of its
    special tokens standing in."""
    from huggingface_hub import snapshot_download
    from mlx_lm.utils import load_tokenizer

    from locals import forced, vocab

    try:
        tok = load_tokenizer(snapshot_download("mlx-community/Qwen2.5-1.5B-Instruct-4bit", local_files_only=True))._tokenizer
    except Exception:
        pytest.skip("tokenizer not cached")
    marker = "<|im_start|>"
    assert tok.convert_tokens_to_ids(marker) in tok.all_special_ids

    class NoConstraint:
        forced_bytes = [b""]

    def pieces(text):
        p = forced.ForcedPlanner(tok, None, NoConstraint())
        starts = p._piece_starts(text.encode())
        return [text[a:b] for a, b in zip(starts, starts[1:] + [len(text)])]

    assert marker not in pieces("x" + marker + "call")  # a special token is no text to a grammar...
    monkeypatch.setattr(vocab, "FORMAT_TOKENS", vocab.FORMAT_TOKENS | {marker})
    assert marker not in pieces("x" + marker + "call")  # (another format's, Gemma 4's say: as before)
    monkeypatch.setattr(vocab, "INKLING_TOKENS", vocab.INKLING_TOKENS | {marker})
    got = pieces("x" + marker + "call")  # ...unless it is Inkling's own
    assert marker in got and tok.encode(marker, add_special_tokens=False) == [tok.convert_tokens_to_ids(marker)]


def test_other_models_are_served_as_before_inkling():
    """What the engine does for Inkling 2 alone: a prompt that requests waiting together share is read once, a
    checkpoint's copy counts the windows it holds, usage says what drafts did, room is kept for a read of its size
    and the prompt cache is smaller beside its weights. A Qwen3.5 (gated delta and attention layers) reads each
    request's prompt, counts its copies and keeps room as it did before."""
    from mlx_lm.models import qwen3_5
    from mlx_lm.models.cache import LRUPromptCache

    from locals import hybrid_batch
    from locals.engine import Controller
    from locals.hybrid_batch import HybridBatchEngine
    from locals.packed import Request

    class Free(Controller):
        eos_ids = [127]

    class Tok:
        eos_token_ids = [127]

        def decode(self, ids):
            return " ".join(map(str, ids))

    text = dict(model_type="qwen3_5_text", hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4,
                num_key_value_heads=2, head_dim=16, vocab_size=128, linear_num_value_heads=4, linear_num_key_heads=2,
                linear_key_head_dim=16, linear_value_head_dim=16, full_attention_interval=2, tie_word_embeddings=True)
    m = qwen3_5.Model(qwen3_5.ModelArgs.from_dict({"model_type": "qwen3_5", "text_config": text}))
    mx.eval(m.parameters())
    tokens = [int(t) for t in mx.random.randint(0, 120, (120,), key=mx.random.key(3)).tolist()]
    same, other = tokens[:100], tokens[:70] + tokens[100:120]
    eng = HybridBatchEngine(m, Tok(), n_slots=4, min_share=8)
    reqs = [Request(list(p), Free(), 6) for p in (same, same, other, same)]
    for r in reqs:
        r.pend, r.fed = [], []
    waiting = list(reqs)
    eng.serve(lambda block: [waiting.pop(0) for _ in list(waiting)], lru=LRUPromptCache(max_size=16), lru_key="tiny")
    assert eng.counters["prefill_tokens"] == 3 * (len(same) - 1) + len(other) - 1
    assert not eng._inkling() and eng._copies_state(3) == 0 and not hybrid_batch._reads_by_size(eng)
    assert getattr(eng.lm, "prompt_cache_bytes", None) is None  # (its prompt cache is sized as before)
    ink_eng = HybridBatchEngine(_model(fused=True), Tok(), n_slots=4)
    assert ink_eng._copies_state(3) > 0 and hybrid_batch._reads_by_size(ink_eng)


# --- grammars: walked, and tool calls typed --------------------------------------------------------------------------

TOOLS = [{"type": "function", "function": {"name": "edit_file", "parameters": {
             "type": "object", "required": ["path", "old", "new"],
             "properties": {"path": {"type": "string"}, "old": {"type": "string"}, "new": {"type": "string"},
                            "count": {"type": "integer"}, "mode": {"enum": ["a", "b"]},
                            "tags": {"type": "array", "items": {"type": "string"}}}}}},
         {"type": "function", "function": {"name": "opt", "parameters": {
             "type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "boolean"}, "c": {"type": ["string", "null"]}}}}},
         {"type": "function", "function": {"name": "bare"}}]


def _call(name, args, header=None):
    import json

    return ("<|message_model|>" + (header or name) + "<|content_invoke_tool_json|>"
            + json.dumps({"name": name, "args": args}, separators=(",", ":"), ensure_ascii=False) + "<|end_message|>")


def _as_the_template(name, args):
    """A call as the model's template writes an earlier turn's: its arguments sorted by name (``dictsort``)."""
    return _call(name, dict(sorted(args.items())))


def test_a_call_is_typed_by_its_tools_schema():
    """A call's arguments are the tool's parameters, sorted as the model's template writes them, the required ones
    there, each of its type, and the JSON's name is the header's: all but the values is forced text (fed in one
    pass), and the reply is what the next request holds in its place."""
    import re

    from locals import formats, oai

    fmt = formats.FORMATS["inkling"]
    rx = fmt.typed_call(TOOLS)
    for name, args in [("edit_file", {"path": "a.py", "old": "x\ny \"q\"", "new": "é"}),
                       ("edit_file", {"path": "a", "old": "b", "new": "c", "mode": "b", "tags": ["q", "r"]}),
                       ("edit_file", {"path": "a", "old": "b", "new": "c", "count": 3, "tags": []}),
                       ("opt", {}), ("opt", {"b": True}), ("opt", {"a": 1, "c": None}), ("opt", {"a": 1, "b": False, "c": "s"}),
                       ("bare", {}), ("bare", {"k": [1, {"z": None}]})]:
        assert re.fullmatch(rx, _as_the_template(name, args)), (name, args)
    for name, args in [("edit_file", {"new": "c", "old": "b"}),  # a required one missing
                       ("edit_file", {"path": "a", "old": "b", "new": "c"}),  # the schema's order, not the template's
                       ("edit_file", {"new": "c", "old": "b", "path": 3}), ("opt", {"c": 1}), ("opt", {"z": 1}),
                       ("edit_file", {"mode": "c", "new": "c", "old": "b", "path": "a"})]:
        assert not re.fullmatch(rx, _call(name, args)), (name, args)
    assert not re.fullmatch(rx, _call("edit_file", {"new": "c", "old": "b", "path": "a"}, header="opt"))
    # the server's grammar of a reply is typed without --typed-tools, and a chosen tool is the only one
    reply = oai.reply_regex(TOOLS, "required", fmt=fmt, preamble=False)
    assert re.fullmatch(reply, _call("opt", {"a": 1}) + _call("bare", {})) and not re.fullmatch(reply, _call("opt", {"z": 1}))
    one = oai.reply_regex(TOOLS, {"type": "function", "function": {"name": "opt"}}, fmt=fmt, preamble=False)
    assert re.fullmatch(one, _call("opt", {"b": False})) and not re.fullmatch(one, _call("bare", {}))


def test_a_turn_sent_back_is_the_reply_it_came_from():
    """Clients send a turn with calls back without its reasoning, and its text trimmed; the model's template writes
    an earlier turn's reasoning. From the reply the server kept, the turn is written as the model wrote it, so the
    next request goes on from the finished row; a turn whose calls the client changed is the client's."""
    from locals import formats

    fmt = formats.FORMATS["inkling"]
    raw = ("<|message_model|><|content_thinking|> Read it first.\n<|end_message|><|message_model|><|content_text|>Reading. <|end_message|>"
           + _as_the_template("edit_file", {"path": "a", "old": "b", "new": {"z": 1, "a": [2]}}))
    call = lambda args: {"id": "c1", "type": "function", "function": {"name": "edit_file", "arguments": args}}  # noqa: E731
    sent = {"role": "assistant", "content": "Reading.", "tool_calls": [call({"path": "a", "new": {"a": [2], "z": 1}, "old": "b"})]}
    got = fmt.restore(sent, raw)
    assert got["reasoning_content"] == " Read it first.\n" and got["content"] == "Reading. "
    assert list(got["tool_calls"][0]["function"]["arguments"]["new"]) == ["z", "a"] and got["tool_calls"][0]["id"] == "c1"
    assert "reasoning_content" not in sent  # (the client's message is not written into)
    assert fmt.restore({**sent, "reasoning_content": "Read it first."}, raw)["reasoning_content"] == " Read it first.\n"
    for other in ({**sent, "tool_calls": [call({"path": "a2", "old": "b", "new": {"z": 1, "a": [2]}})]},  # another call
                  {**sent, "content": "Something else."}, {**sent, "reasoning_content": "My own thought."},
                  {**sent, "tool_calls": sent["tool_calls"] * 2}):
        assert fmt.restore(other, raw) is other
    bare = _as_the_template("opt", {"a": 1})  # (a reply that went straight to its call)
    got = fmt.restore({"role": "assistant", "content": "", "tool_calls": [{"id": "c2", "function": {"name": "opt", "arguments": {"a": 1}}}]}, bare)
    assert got["content"] == "" and "reasoning_content" not in got


def test_requests_with_one_prompt_asked_at_once_read_it_once():
    """An agent's versions of one part are asked at once with one prompt: the first reads it, and the prompt cache has
    it for the others (and what two prompts share, for the second); the replies are those of requests asked alone."""
    from mlx_lm.models.cache import LRUPromptCache

    from locals.engine import Controller
    from locals.hybrid_batch import HybridBatchEngine
    from locals.packed import Request

    class Free(Controller):
        eos_ids = [127]

    class Tok:  # (the engine writes a finished reply's text)
        eos_token_ids = [127]

        def decode(self, ids):
            return " ".join(map(str, ids))

    m = _model(seed=12, experts="q", fused=True)
    tokens = [int(t) for t in mx.random.randint(0, 120, (60,), key=mx.random.key(3)).tolist()]
    same, other = tokens[:40], tokens[:30] + tokens[45:60]

    def serve(prompts, share=True):
        eng = HybridBatchEngine(m, Tok(), n_slots=4, share_prefix=share, min_share=8)
        reqs = [Request(list(p), Free(), 6) for p in prompts]
        for r in reqs:
            r.pend, r.fed = [], []
        waiting = list(reqs)
        eng.serve(lambda block: [waiting.pop(0) for _ in list(waiting)], lru=LRUPromptCache(max_size=16), lru_key="tiny")
        return [r.out for r in reqs], eng.counters["prefill_tokens"]

    alone = [serve([p], share=False)[0][0] for p in (same, other)]
    outs, read = serve([same, same, other, same])
    assert outs == [alone[0], alone[0], alone[1], alone[0]]
    assert read == (len(same) - 1) + (len(other) - 1 - 30)  # the prompt once, and the other's own end
    assert serve([same, same, other, same], share=False)[1] == 3 * (len(same) - 1) + len(other) - 1


def test_a_fused_model_asks_for_walked_grammars():
    """7 bytes a state a token over 201,024 tokens: a set of tools' tables were 1.3 GB beside 15.6 GB of weights."""
    assert getattr(_model(fused=True), "walk_constraints", False) and not getattr(_model(), "walk_constraints", False)


def test_a_fused_model_says_what_its_prompts_need():
    """The engine reads its prompts in the model's chunk, keeps room for a read of its size (a long conversation's
    next request has a few dozen tokens to read) and, where the weights leave little, a small prompt cache."""
    from locals.hybrid_batch import HybridBatchEngine

    m = _model(fused=True)
    assert m.prefill_chunk_tokens == inkling.PREFILL_CHUNK and m.read_room_by_size and m.prompt_cache_bytes < 2 << 30
    eng = HybridBatchEngine(m, None, n_slots=2)
    eng._note_read(40, 100 << 20), eng._note_read(inkling.PREFILL_CHUNK, 900 << 20), eng._note_read(2048, 2900 << 20)
    assert eng._read_bytes(40) < eng._read_bytes(6000) == (900 << 20) * 7 // 6  # (a chunk at most, whatever is left)
    cache, seen = m.make_cache(), []
    eng._read_chunk = lambda cache, feed, n: seen.append(n) or n
    eng._run(cache, list(range(3 * inkling.PREFILL_CHUNK)))
    assert seen == [inkling.PREFILL_CHUNK] * 3


def test_a_walked_grammar_tries_a_drafts_tokens():
    from locals.regex import DEAD, compile_dfa
    from locals.walk import WalkController

    class Vocab:
        token_bytes = [b"ab", b"c", b"a", None, b"abc"]

    class WC:
        dfa, vocab = compile_dfa("(ab)+c"), Vocab()

    WC.only_eos = WC.dfa.accepting & ((WC.dfa.table != DEAD).sum(axis=1) == 0)
    ctl = WalkController.__new__(WalkController)
    ctl.wc, ctl.eos_ids, ctl.canonical, ctl.q = WC, [3], False, WC.dfa.start
    q = ctl.draft_step(ctl.q, 0)
    assert q is not None and ctl.draft_step(ctl.q, 1) is None and ctl.draft_step(q, 3) is None  # (the end is no draft)
    assert ctl.draft_step(q, 4) is not None and not ctl.draft_finished(q) and ctl.draft_finished(ctl.draft_step(q, 1))
    assert ctl.q == WC.dfa.start and not hasattr(ctl, "step_config")  # (the one-stream engine's sign of token tables)


# --- the draft model (locals/inkling_draft.py) -----------------------------------------------------------------------

def _draft_state(m, cache):
    own = len(cache) - len(m.mtp.layers)
    toks, probs = m.mtp.draft(7, cache[own:])
    return toks.tolist(), probs


@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("prompt_len", [3, 14])
def test_the_draft_models_context_is_the_targets_passes(fused, prompt_len):
    """The draft model reads what the target's passes left in three caches after the target's own: the same draft
    whether the text went in as one pass, a token at a time (in kernels), or with a draft's end taken back; in a
    window not yet full and in a full one. And the target computes what it computes without a draft model."""
    from mlx_lm.models.cache import ArraysCache

    m, plain = _model(seed=11, experts="q", fused=fused, draft=True), _model(seed=11, experts="q", fused=fused)
    if not fused:
        m.mtp.bind(m)
    assert len(m.make_cache()) == len(plain.make_cache()) + 3
    prompt = [int(t) for t in mx.random.randint(0, 120, (prompt_len,), key=mx.random.key(8)).tolist()]
    fed, dropped = [42, 8, 77, 5], [19, 3, 101]
    whole = _batch_of_one(m, prompt + fed)
    steps, back = _batch_of_one(m, prompt), _batch_of_one(m, prompt)
    for t in fed:
        mx.eval(m(mx.array([[t]]), cache=steps))
    for c in back:
        if isinstance(c, ArraysCache):
            c.want_states = True
    mx.eval(m(mx.array([fed + dropped]), cache=back))
    inkling.rewind(back, len(dropped))
    assert m.mtp.draft(7, whole[len(whole) - 3:]) is None  # (a merged cache: no pass yet whose last token the head reads)
    for c in (whole, steps, back):
        mx.eval(m(mx.array([[9]]), cache=c))
    want_t, want_p = _draft_state(m, whole)
    assert len(want_t) == 7 and float(want_p.min()) > 0
    for other in (steps, back):
        got_t, got_p = _draft_state(m, other)
        assert got_t == want_t and _close(got_p, want_p, 1e-3)
    # the target computes what it computes with nothing reading its passes
    a, b = _batch_of_one(m, prompt), _batch_of_one(m, prompt)
    with_draft = m(mx.array([fed]), cache=a)[0]
    m.model.language_model.taps = None
    assert _close(with_draft, m(mx.array([fed]), cache=b)[0])


def test_the_draft_is_the_one_its_unquantized_head_makes(monkeypatch):
    """8-bit folded Markov head with fused Metal step/reduce+GRU matches float32 reference with active softcap."""
    monkeypatch.setitem(DRAFT, "markov_rank", 64)
    m = _model(seed=11, experts="q", fused=False, draft=True)
    m.lm_head.weight = (m.lm_head.weight * 8.0).astype(mx.bfloat16)
    m.lm_head = nn.QuantizedLinear.from_linear(m.lm_head, group_size=32, bits=8)
    m.mtp.set_dtype(mx.bfloat16)
    m.mtp.softcap = 5.0
    mx.eval(m.parameters())
    assert inkling.fuse(m) == TEXT["num_hidden_layers"]
    assert m.mtp._fold[1] is not None
    cache = _batch_of_one(m, [int(t) for t in mx.random.randint(0, 120, (14,), key=mx.random.key(8)).tolist()])
    mx.eval(m(mx.array([[9]]), cache=cache))
    d, own = m.mtp, cache[len(cache) - 3:]
    toks, probs = d.draft(7, own)
    embed = m.model.language_model.embed(mx.array([[7]]))
    x, residual = mx.concatenate([embed, mx.broadcast_to(d.mask_embed.astype(embed.dtype), (1, d.block - 1, embed.shape[-1]))], axis=1), None
    for layer, entry in zip(d.layers, own):
        x, residual = layer(x, residual, entry)
    x = d.norm(x.astype(mx.float32) + residual.astype(mx.float32)).astype(embed.dtype)[:, 1:]
    head = d.markov_head
    w = mx.dequantize(m.lm_head.weight, m.lm_head.scales, m.lm_head.biases,
                      group_size=m.lm_head.group_size, bits=m.lm_head.bits).astype(mx.float32)
    ctx, state = head.context(x, d.mix(own[0].ink_feats[:, -1:], -1, head.dflare_norm)), mx.zeros((1, 64), x.dtype)
    prev, want_t, want_p = mx.array([7]), [], []
    for i in range(d.block - 1):
        state, latent = head.step(state, prev, ctx[:, i])
        logits = m.lm_head(x[:, i]).astype(mx.float32) + head.hidden_out(latent).astype(mx.float32) @ w.T
        logits = (d.softcap * mx.tanh(logits / d.softcap))[:, :120]
        prev = mx.argmax(logits, axis=-1)
        want_t.append(int(prev[0])), want_p.append(float(mx.softmax(logits, axis=-1).max()))
    assert toks.tolist() == want_t and _close(probs, mx.array(want_p), 1e-2)
    d.softcap = 0.0
    _, uncapped_probs = d.draft(7, own)
    assert float(mx.max(mx.abs(uncapped_probs - probs)).item()) > 0.05


@pytest.mark.parametrize("batch", [False, True])
def test_a_window_not_yet_full_gives_the_draft_only_the_keys_written(batch):
    """Rotating window returns only written keys before and after wrapping."""
    from mlx_lm.models.cache import BatchRotatingKVCache, RotatingKVCache

    from locals.inkling_draft import _stored

    c = BatchRotatingKVCache(16, [0]) if batch else RotatingKVCache(max_size=16)
    written = [mx.random.normal((1, 2, 3, 8), key=mx.random.key(1))]
    c.update_and_fetch(written[0], written[0])
    written.append(mx.random.normal((1, 2, 1, 8), key=mx.random.key(2)))
    c.update_and_fetch(written[1], written[1])
    assert c.keys.shape[2] == 16
    keys, values = _stored(c)
    assert keys.shape[2] == values.shape[2] == 4 and bool(mx.array_equal(keys, mx.concatenate(written, axis=2)))
    for i in range(20):
        one = mx.random.normal((1, 2, 1, 8), key=mx.random.key(10 + i))
        c.update_and_fetch(one, one)
    assert _stored(c)[0].shape[2] == 16


def test_a_build_without_the_draft_model_has_none(monkeypatch):
    m = _model(fused=True)
    assert "mtp" not in m and getattr(m.model.language_model, "taps", None) is None
    monkeypatch.setenv("LOCALS_INKLING_DRAFT", "0")
    off = _model(fused=True, draft=True)
    assert off.draft_off and len(off.make_cache()) == len(m.make_cache()) and off.model.language_model.taps is None


def test_the_build_downloads_only_what_its_folder_lacks(tmp_path, monkeypatch):
    """A release folder downloaded for a build without the draft model has no mtp.safetensors: --draft-only gets its
    0.64 GB alone (a folder deleted after the build too), and a build made again gets the draft model's file."""
    import json

    import huggingface_hub

    from locals import convert_inkling as conv

    asked = []
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda repo, local_dir, allow_patterns: asked.append(allow_patterns))
    monkeypatch.setattr(conv, "add_draft", lambda *a, **k: None)
    monkeypatch.setattr(conv, "convert", lambda *a, **k: None)
    src, out = tmp_path / "release", tmp_path / "build"
    src.mkdir(), out.mkdir()
    (src / "config.json").write_text(json.dumps({"mtp_config": {}}))
    (out / "config.json").write_text(json.dumps({"quantization": {}}))
    (src / conv.WEIGHTS).write_bytes(b"")
    conv.main(["--src", str(src), "--out", str(out), "--draft-only"])
    assert asked[-1] == conv.SMALL + [conv.DRAFT]
    conv.main(["--src", str(src), "--out", str(out)])
    assert asked[-1] == conv.SMALL + [conv.DRAFT]
    (src / conv.DRAFT).write_bytes(b"")
    n = len(asked)
    conv.main(["--src", str(src), "--out", str(out), "--draft-only"])
    conv.main(["--src", str(src), "--out", str(out)])
    assert len(asked) == n  # (all there: nothing downloaded)
    (src / conv.WEIGHTS).unlink(), (src / conv.DRAFT).unlink()
    conv.main(["--src", str(src), "--out", str(out), "--draft-only"])
    assert asked[-1] == conv.SMALL + [conv.DRAFT]  # (the weights deleted after the build: not downloaded again)


@pytest.mark.parametrize("rows", [1, 2])
def test_a_build_with_an_adapter_clears_the_experts_output_of_its_direction(rows):
    """A build made with --adapter has a direction a layer (``mlp.ablate``): the experts' summed output is without
    it, in the reference and in the kernels (combine's own variant), a token at a time and a few tokens a pass."""
    ref, fused = _model(experts="q", adapter=True), _model(experts="q", adapter=True, fused=True)
    plain = _model(experts="q")
    layer = ref.model.language_model.layers[2]
    x = mx.random.normal((1, 3, 64))
    d = layer.mlp.ablate
    assert float(mx.abs(layer.mlp(x) @ d).max()) < 1e-4 < float(mx.abs(plain.model.language_model.layers[2].mlp(x) @ d).max())
    toks = mx.random.randint(0, 120, (rows, 24), key=mx.random.key(8))
    a, b = ref.make_cache(), fused.make_cache()
    assert _close(fused(toks[:, :5], cache=b), ref(toks[:, :5], cache=a))
    assert not _close(plain(toks[:, :5]), ref(toks[:, :5]))  # (it is another model than the one without)
    for i in range(5, 14):
        assert _close(fused(toks[:, i:i + 1], cache=b), ref(toks[:, i:i + 1], cache=a)), i
    if rows == 1:  # (a text's few tokens in one pass of the kernels)
        assert _close(fused(toks[:, 14:20], cache=b), ref(toks[:, 14:20], cache=a))


def test_an_adapter_file_is_read_and_one_of_another_shape_refused(tmp_path):
    """convert_inkling reads a GGUF adapter's metadata and float tensors (dimensions the other way round, as weights
    have them), and ``add_adapter`` takes only a LoRA for this architecture."""
    import struct

    import numpy as np

    from locals import convert_inkling as conv

    def text(t):
        return struct.pack("<Q", len(t)) + t.encode()

    def gguf(arch):
        a, b = np.arange(6, dtype=np.float32), np.ones(4, dtype=np.float16)
        head = b"GGUF" + struct.pack("<IQQ", 3, 2, 2)
        head += text("general.architecture") + struct.pack("<I", 8) + text(arch)
        head += text("adapter.type") + struct.pack("<I", 8) + text("lora")
        head += text("x.lora_a") + struct.pack("<IQQIQ", 2, 3, 2, 0, 0)  # (GGUF: 3 wide, 2 rows)
        head += text("x.lora_b") + struct.pack("<IQIQ", 1, 4, 1, 32)
        pad = (-len(head)) % 32
        return head + b"\0" * pad + a.tobytes() + b"\0" * 8 + b.tobytes()

    path = tmp_path / "a.gguf"
    path.write_bytes(gguf("inkling2_loop"))
    meta, tensors = conv.read_gguf(path)
    assert meta["adapter.type"] == "lora" and tensors["x.lora_a"].shape == (2, 3) and tensors["x.lora_a"][1, 2] == 5
    assert tensors["x.lora_b"].dtype == np.float32 and tensors["x.lora_b"].tolist() == [1, 1, 1, 1]
    path.write_bytes(gguf("llama"))
    with pytest.raises(ValueError, match="not a LoRA adapter for inkling2_loop"):
        conv.add_adapter(tmp_path, path, tmp_path / "out")


def test_an_adapter_build_leaves_the_base_build_as_it_is(tmp_path):
    """The new build links the base build's files: written into the base's own folder (--out left at the build's
    default), each link took the place of the file it linked, and the build's weights were gone. Such an --out is
    refused before anything is read, and so is one with files of its own where the base's are linked."""
    from locals import convert_inkling as conv

    base, adapter = tmp_path / "build", tmp_path / "a.gguf"
    base.mkdir()
    (base / "model-00001-of-00004.safetensors").write_bytes(b"weights")
    (base / "config.json").write_text("{}")
    adapter.write_bytes(b"not read")
    for out in (base, tmp_path / "build" / ".." / "build"):
        with pytest.raises(ValueError, match="needs a folder of its own"):
            conv.add_adapter(base, adapter, out)
    taken = tmp_path / "taken"
    taken.mkdir()
    (taken / "model-00001-of-00004.safetensors").write_bytes(b"other")
    with pytest.raises(ValueError, match="files of its own"):
        conv.add_adapter(base, adapter, taken)
    with pytest.raises(SystemExit):
        conv.main(["--adapter", str(adapter), "--base", str(base)])  # (no --out: its default is a build's folder)
    assert (base / "model-00001-of-00004.safetensors").read_bytes() == b"weights"
    assert (taken / "model-00001-of-00004.safetensors").read_bytes() == b"other"


# --- Inkling 2 Mini Base: the checkpoint before post-training (text to continue, no chat template, no draft model) ----

def _release(m, path):
    """The tensors of ``m`` (its experts quantized as the release's) in a file under the release's names: the experts'
    bytes, their scales, and the two numbers their global scale is made of."""
    out = {}
    for k, v in tree_flatten(m.parameters()):
        if k == "lm_head.weight":
            out["model.llm.unembed.weight"] = v
        elif ".mlp.experts." in k:
            prefix, proj, kind = k.rsplit(".", 2)
            name = f"model.llm.{prefix[len('model.language_model.'):]}.{'w13' if proj == 'gate_up_proj' else 'w2'}_weight"
            if kind == "weight":
                out[name] = v.view(mx.uint8)
            elif kind == "scales":
                out[name + "_scale"] = v
            else:  # (the release's two numbers: amax times 2688 over the denominator)
                out[name + "_amax"], out[name + "_outer_scale_denominator"] = v.reshape(-1), mx.array([ink.NVFP4_SCALE])
        else:
            if k.endswith("conv1d.weight"):
                v = v.swapaxes(1, 2)
            out["model.llm." + k[len("model.language_model."):]] = v
    out["model.visual.backbone.weight"] = mx.zeros((4, 4))  # (the vision tower: left out)
    mx.save_safetensors(str(path), out)


def test_inkling_base_is_its_builds_folder(tmp_path, monkeypatch):
    """``inkling-base`` is the folder its build is made in on first use; a build that links the release's file is
    whole only while that file is where the link says."""
    import json

    from locals import defaults

    monkeypatch.setenv("HOME", str(tmp_path))
    build = defaults.inkling_base_build()
    assert build == str(tmp_path / "models" / "Inkling-2-Mini-Base-MLX-nvfp4")
    for name in ("inkling-base", "Inkling-2-Mini-Base", "inkling2-mini-base"):
        assert defaults.model_id(name) == build
    assert defaults.is_inkling_base_build(build) and not defaults.inkling_base_ready(build)
    assert not defaults.is_inkling_base_build(str(tmp_path / "models" / "Inkling-2-Mini-MLX-nvfp4"))  # (Inkling 2 Mini's)
    assert not defaults.is_inkling_base_build(defaults.MODELS["qwen3.5-4b"])
    folder, release = tmp_path / "models" / "Inkling-2-Mini-Base-MLX-nvfp4", tmp_path / "release.safetensors"
    folder.mkdir(parents=True)
    (folder / "config.json").write_text(json.dumps({"release_weights": {"file": defaults.INKLING_LINK, "bytes": 1000}}))
    assert defaults.inkling_base_ready(build)
    (folder / defaults.INKLING_LINK).symlink_to(release)
    assert not defaults.inkling_base_ready(build)  # (the release deleted: the build is made again)
    release.write_bytes(b"\0" * 5000)
    (folder / "model-00001-of-00001.safetensors").write_bytes(b"\0" * 300)
    assert defaults.inkling_base_ready(build)
    assert abs(defaults.weights_gb(build) * 2**30 - 1300) < 1  # what it holds of the release's file, not the file


def test_inkling_base_is_made_on_first_use(tmp_path, monkeypatch, capsys):
    """The first command that names it makes the build with the converter, from the base model's release; a Mac
    whose GPU cannot hold it is told so before the 19.5 GB download."""
    import subprocess

    from locals import app, defaults

    monkeypatch.setenv("HOME", str(tmp_path))
    build, ran = defaults.inkling_base_build(), []
    monkeypatch.setattr(defaults, "gpu_limit_gb", lambda: 21.0)
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: ran.append(cmd) or subprocess.CompletedProcess(cmd, 0))
    app.fetch_model(build)
    assert ran[0][1:] == ["-m", "locals.convert_inkling", "--repo", "thinkingmachines/Inkling-2-Mini-Base", "--out", build]
    assert "19.5 GB" in capsys.readouterr().out
    monkeypatch.setattr(defaults, "gpu_limit_gb", lambda: 10.7)
    monkeypatch.setattr(defaults, "memory_gb", lambda: 16.0)
    with pytest.raises(SystemExit, match="14.5 GB of weights"):
        app.fetch_model(build)
    assert len(ran) == 1


def test_a_build_that_links_the_release_holds_what_a_whole_one_does(tmp_path):
    """``--link`` leaves the experts the build keeps as released in the release's file: the build's own files are the
    rest, the model takes those experts from the linked file under the release's names and reads nothing else of it,
    and its weights are the whole build's, tensor for tensor."""
    import json

    from mlx_lm.utils import load_model

    from locals import convert_inkling as conv
    from locals import defaults
    from locals.models import register

    register()
    text = {**TEXT, "hidden_size": 64, "vocab_size": 128}
    m = _model(experts="q")
    src, whole, linked = tmp_path / "release", tmp_path / "whole", tmp_path / "linked"
    src.mkdir()
    _release(m, src / conv.WEIGHTS)
    (src / "config.json").write_text(json.dumps({"model_type": "inkling2_loop", "text_config": {**text, "loop_config": LOOP},
                                                 "vision_config": {}}))
    log = []
    conv.convert(src, whole, log=log.append, repo=conv.BASE_REPO)
    conv.convert(src, linked, log=log.append, repo=conv.BASE_REPO, link=True)
    assert (linked / conv.LINK).is_symlink() and not (whole / conv.LINK).exists()
    used = json.loads((linked / "config.json").read_text())["release_weights"]
    own = sum(f.stat().st_size for f in linked.glob("model-0*.safetensors"))
    assert used["file"] == conv.LINK == defaults.INKLING_LINK and 0 < own < sum(f.stat().st_size for f in whole.glob("*.safetensors"))
    assert abs(defaults.weights_gb(str(linked)) / defaults.weights_gb(str(whole)) - 1) < 0.02
    assert "Inkling 2 Mini Base" in (linked / "README.md").read_text() and "has to stay" in (linked / "README.md").read_text()
    a, _ = load_model(whole)
    b, _ = load_model(linked)
    pa, pb = dict(tree_flatten(a.parameters())), dict(tree_flatten(b.parameters()))
    assert pa.keys() == pb.keys() and all(v.dtype == pb[k].dtype and bool(mx.array_equal(v, pb[k])) for k, v in pa.items())
    assert type(b.layers[0].mlp.experts.down_proj).__name__ == type(a.layers[0].mlp.experts.down_proj).__name__ != "SwitchLinear"
    toks = mx.random.randint(0, 120, (1, 12), key=mx.random.key(2))
    assert bool(mx.array_equal(a(toks), b(toks)))
    conv.convert(src, linked, log=log.append, repo=conv.BASE_REPO, link=True)  # (made again over itself)
    c, _ = load_model(linked)
    assert bool(mx.array_equal(a(toks), c(toks)))


def test_the_base_models_build_asks_for_no_draft_model_and_for_the_disk(tmp_path, monkeypatch):
    """The base model's release has no draft model, so none is downloaded for its build; and a disk that cannot take
    the download and the build is told so before either, with what ``--link`` needs instead."""
    import json
    import shutil
    from collections import namedtuple

    import huggingface_hub

    from locals import convert_inkling as conv

    asked, made = [], []
    monkeypatch.setattr(huggingface_hub, "snapshot_download",
                        lambda repo, local_dir, allow_patterns: asked.append((repo, allow_patterns)))
    monkeypatch.setattr(conv, "convert", lambda *a, **k: made.append(k))
    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr(shutil, "disk_usage", lambda p: usage(500e9, 400e9, 100e9))
    src, out = tmp_path / "Inkling-2-Mini-Base", tmp_path / "build"
    conv.main(["--repo", conv.BASE_REPO, "--src", str(src), "--out", str(out)])
    assert asked == [(conv.BASE_REPO, conv.SMALL + [conv.WEIGHTS])] and made[-1]["repo"] == conv.BASE_REPO and not made[-1]["link"]
    monkeypatch.setattr(shutil, "disk_usage", lambda p: usage(500e9, 480e9, 20e9))
    with pytest.raises(SystemExit, match="needs 35 GB of disk.*--link"):
        conv.main(["--repo", conv.BASE_REPO, "--src", str(src), "--out", str(out)])
    with pytest.raises(SystemExit, match="needs 24 GB of disk"):
        conv.main(["--repo", conv.BASE_REPO, "--src", str(src), "--out", str(out), "--link"])
    src.mkdir()
    (src / conv.WEIGHTS).write_bytes(b""), (src / "config.json").write_text(json.dumps({}))
    conv.main(["--repo", conv.BASE_REPO, "--src", str(src), "--out", str(out), "--link"])  # (the release is there: 4 GB)
    assert made[-1]["link"] and len(asked) == 1


def test_a_base_model_is_asked_for_text_and_says_why_it_takes_no_messages(tmp_path):
    """An Inkling 2 whose tokenizer has no chat template (the base model's release has none) continues text: a chat
    request is refused with the reason, in words a client can show; a model with a template, and any other model
    without one, is asked as before."""
    import json
    from types import SimpleNamespace

    from locals.server import Server

    def server(model_type, template):
        folder = tmp_path / f"{model_type}-{bool(template)}"
        folder.mkdir()
        (folder / "config.json").write_text(json.dumps({"model_type": model_type}))
        srv = Server.__new__(Server)
        srv.model_id, srv.short, srv.thinking, srv._text_only, srv._sealed = str(folder), "m", False, {}, {}
        tok = SimpleNamespace(chat_template=template)
        srv.service = lambda engine: SimpleNamespace(tokenizer=tok)
        return srv

    base = server("inkling2_loop", None)
    assert base._continues_text("locals")
    with pytest.raises(ValueError, match="continues text.*no chat template.*/v1/completions"):
        base.prepare({"messages": [{"role": "user", "content": "hi"}]})
    assert not server("inkling2_loop", "<|content_invoke_tool_json|>{{ messages }}")._continues_text("locals")
    assert not server("qwen3_5", None)._continues_text("locals")


def test_a_raw_prompt_keeps_prefixes_on_inkling_alone():
    """A raw prompt's end and the last multiple of 2,048 tokens before it are kept on Inkling 2 (its state cannot be
    cut back to a prefix, and it reads 300 tokens a second); a short prompt keeps none, and no other model does."""
    from types import SimpleNamespace

    from locals.server import Server

    def server(model):
        srv = Server.__new__(Server)
        srv.service = lambda engine: SimpleNamespace(_eng=SimpleNamespace(model=model))
        return srv

    srv = server(_model(fused=True))
    assert srv._text_checkpoints("locals", 100) == []  # (under the model's 192 tokens: cheaper read again)
    assert srv._text_checkpoints("locals", 1000) == [(999, "shared")]
    assert srv._text_checkpoints("locals", 2050) == [(2048, "user"), (2049, "shared")]
    assert srv._text_checkpoints("locals", 2049) == [(2048, "shared")]  # (never the end twice)
    assert srv._text_checkpoints("locals", 30001) == [(28672, "user"), (30000, "shared")]
    assert srv._text_checkpoints("mlx", 30001) == []
    assert server(_model())._text_checkpoints("locals", 30001) == []  # (a model without the hint: as before)
    assert server(SimpleNamespace())._text_checkpoints("locals", 30001) == []


def test_a_prompt_asked_again_or_with_another_end_starts_from_its_kept_prefix(tmp_path):
    """With a raw prompt's prefixes kept, the same prompt again reads nothing and gives the reply it gave, a longer
    one reads its own end, and one that shares only its start goes on from the kept multiple, which the SSD has."""
    from locals import hybrid_batch
    from locals.engine import Controller
    from locals.hybrid_batch import DiskPromptCache, HybridBatchEngine
    from locals.packed import Request

    class Free(Controller):
        eos_ids = [127]

    class Tok:
        eos_token_ids = [127]

        def decode(self, ids):
            return " ".join(map(str, ids))

    m = _model(seed=12, experts="q", fused=True)
    object.__setattr__(m, "disk_checkpoint_tokens", 16)
    tokens = [int(t) for t in mx.random.randint(0, 120, (90,), key=mx.random.key(3)).tolist()]
    p, longer, other = tokens[:60], tokens[:70], tokens[:48] + tokens[75:90]
    eng = HybridBatchEngine(m, Tok(), n_slots=4, min_share=8)
    eng.disk = DiskPromptCache(tmp_path / "snapshots")
    lru = hybrid_batch.chain_cache(max_size=16, max_bytes=1 << 30)

    def ask(prompt, cps):
        r = Request(list(prompt), Free(), 6)
        r.pend, r.fed, r.checkpoints = [], [], list(cps)
        waiting = [r]
        eng.serve(lambda block: [waiting.pop(0) for _ in list(waiting)], lru=lru, lru_key="tiny")
        return r.out, eng.counters["prefill_tokens"]  # (the tokens this call read)

    first, read = ask(p, [(32, "user"), (59, "shared")])
    assert read == 59
    plain = HybridBatchEngine(m, Tok(), n_slots=4, min_share=8)
    r = Request(list(p), Free(), 6)
    r.pend, r.fed = [], []
    waiting = [r]
    plain.serve(lambda block: [waiting.pop(0) for _ in list(waiting)], lru=hybrid_batch.chain_cache(16, 1 << 30), lru_key="tiny")
    assert first == r.out  # (a float32 model with a decisive router: read in two parts or whole, the same reply)
    again, read = ask(p, [(32, "user"), (59, "shared")])
    assert (again, read) == (first, 0)
    _, read = ask(longer, [(32, "user"), (69, "shared")])
    assert read == 10
    _, read = ask(other, [(32, "user"), (62, "shared")])
    assert read == 62 - 32  # (from the multiple: the SSD's copy, the prompt cache's having given way to the end's)


def test_a_kept_prefix_larger_than_the_prompt_cache_is_not_copied_into_it(tmp_path, monkeypatch):
    """A state that the whole prompt cache cannot hold went out of it as it went in, with the entries before it, and
    its copy made the request write its keys and values a second time: such a prefix goes to the SSD alone, and the
    next request starts from there."""
    from locals import hybrid_batch
    from locals.engine import Controller
    from locals.hybrid_batch import DiskPromptCache, HybridBatchEngine
    from locals.packed import Request

    class Free(Controller):
        eos_ids = [127]

    class Tok:
        eos_token_ids = [127]

        def decode(self, ids):
            return " ".join(map(str, ids))

    m = _model(seed=12, experts="q", fused=True)
    object.__setattr__(m, "disk_checkpoint_tokens", 16)
    tokens = [int(t) for t in mx.random.randint(0, 120, (90,), key=mx.random.key(3)).tolist()]
    p, other = tokens[:60], tokens[:48] + tokens[75:90]
    copies = []
    real = hybrid_batch.copy.deepcopy
    monkeypatch.setattr(hybrid_batch.copy, "deepcopy", lambda x, *a: copies.append(1) or real(x, *a))

    def ask(lru, prompt, cps, folder):
        eng = HybridBatchEngine(m, Tok(), n_slots=4, min_share=8)
        eng.disk = DiskPromptCache(tmp_path / folder)
        r = Request(list(prompt), Free(), 6)
        r.pend, r.fed, r.checkpoints = [], [], list(cps)
        waiting = [r]
        eng.serve(lambda block: [waiting.pop(0) for _ in list(waiting)], lru=lru, lru_key="tiny")
        return r.out, eng.counters["prefill_tokens"], eng

    small = hybrid_batch.chain_cache(max_size=16, max_bytes=2000)  # (less than one state of this model)
    out, read, eng = ask(small, p, [(32, "user"), (59, "shared")], "a")
    assert read == 59 and not copies and eng.disk.longest(p) == 59 and eng.disk.longest(other) == 32
    assert hybrid_batch._outgrows(small, eng.model.make_cache()) is False  # (an empty state: nothing to hold)
    _, read, _ = ask(small, other, [(32, "user"), (62, "shared")], "a")
    assert read == 62 - 32 and not copies  # (from the SSD's copy)
    large = hybrid_batch.chain_cache(max_size=16, max_bytes=1 << 30)
    out2, read, _ = ask(large, p, [(32, "user"), (59, "shared")], "b")
    assert copies and out2 == out


@pytest.mark.parametrize("rows", [1, 2])
def test_full_layers_keys_and_values_in_8_bits(rows):
    """With ``kv8`` the full layers keep their keys and values as 8-bit groups (locals/qkv.py): a step in kernels
    attends to them in place, with the distance's bias and the row's sink, as the reference does to them unpacked;
    a text's few tokens in one pass too, and tokens taken back (a draft's end) leave the cache as it was."""
    from locals import qkv

    text = {**TEXT, "head_dim": 128, "num_attention_heads": 4, "num_key_value_heads": 2}  # (groups of 64 need 128)
    mx.random.seed(0)

    def model(fused):
        mx.random.seed(0)
        m = ink.Model(ink.ModelArgs.from_dict({"model_type": "inkling2_loop", "text_config": {**text, "loop_config": LOOP}}))
        m.update(tree_unflatten([(k, mx.random.normal(v.shape) * (v.shape[-1] if v.ndim > 1 else 16) ** -0.5 if not k.endswith(("norm.weight", "l2_clip.scale")) else 1 + 0.1 * mx.random.normal(v.shape))
                                 for k, v in tree_flatten(m.parameters())]))
        mx.eval(m.parameters())
        if fused:
            assert inkling.fuse(m) == 8
        object.__setattr__(m, "kv8", True)
        return m

    ref, fused = model(False), model(True)
    toks = mx.random.randint(0, 120, (rows, 30), key=mx.random.key(4))
    a, b = ref.make_cache(), fused.make_cache()
    assert sum(isinstance(c, qkv.QuantizedKVCache8) for c in b) == sum(not l.sliding for l in fused.model.language_model.visits)
    assert _close(fused(toks[:, :6], cache=b), ref(toks[:, :6], cache=a), 2e-3)
    b = [c.merge([c] * 1) if rows == 1 else c for c in b] if rows == 1 else b  # (one row as the engine holds it)
    for i in range(6, 16):
        assert _close(fused(toks[:, i:i + 1], cache=b), ref(toks[:, i:i + 1], cache=a), 2e-3), i
    if rows == 1:
        assert _close(fused(toks[:, 16:21], cache=b), ref(toks[:, 16:21], cache=a), 2e-3)  # (a pass of five)


def test_a_saved_state_with_8_bit_keys_and_values_goes_on_where_it_was(tmp_path):
    """A state saved to a file comes back with its 8-bit triples as tuples and its offset as it was (the buffers are
    longer than the text): mlx-lm hands lists, which no pass took for 8-bit keys, so the first request that started
    from a prefix kept on the SSD failed. The loaded state continues as the one in memory does, bit for bit."""
    from mlx_lm.models.cache import load_prompt_cache, save_prompt_cache

    from locals import hybrid_batch, qkv

    text = {**TEXT, "head_dim": 128, "num_attention_heads": 4, "num_key_value_heads": 2}
    mx.random.seed(0)
    m = ink.Model(ink.ModelArgs.from_dict({"model_type": "inkling2_loop", "text_config": {**text, "loop_config": LOOP}}))
    m.update(tree_unflatten([(k, mx.random.normal(v.shape) * (v.shape[-1] if v.ndim > 1 else 16) ** -0.5 if not k.endswith(("norm.weight", "l2_clip.scale")) else 1 + 0.1 * mx.random.normal(v.shape))
                             for k, v in tree_flatten(m.parameters())]))
    assert inkling.fuse(m) == 8
    object.__setattr__(m, "kv8", True)
    toks = mx.random.randint(0, 120, (1, 30), key=mx.random.key(4))
    held = m.make_cache()
    m(toks[:, :11], cache=held)
    mx.eval([c.state for c in held])
    save_prompt_cache(str(tmp_path / "state.safetensors"), held)
    loaded = load_prompt_cache(str(tmp_path / "state.safetensors"))
    full = [c for c in loaded if isinstance(c, qkv.QuantizedKVCache8)]
    assert len(full) == sum(not layer.sliding for layer in m.model.language_model.visits)
    assert all(isinstance(c.keys, tuple) and isinstance(c.values, tuple) and c.offset == 11 < c.keys[0].shape[-2] for c in full)
    assert hybrid_batch._marks(loaded) is not None  # (what a prompt's chunk notes of each layer before it is read)
    assert bool(mx.array_equal(m(toks[:, 11:19], cache=loaded), m(toks[:, 11:19], cache=held)))  # (a pass of eight)
    assert bool(mx.array_equal(m(toks[:, 19:20], cache=loaded), m(toks[:, 19:20], cache=held)))


def test_a_full_layers_queries_a_block_at_a_time_are_the_same_attention(monkeypatch):
    """A chunk's queries go through a full layer a block at a time, each block evaluated before the next is made
    (all of them in one evaluation held every block's scores to the end: 2.4 GB for a 512-token chunk after 30,000
    tokens, where a block is 0.2). Evaluating them in turn changes nothing of the result, bit for bit, and the
    blocks give what all the queries at once give, to rounding."""
    ref = _model(seed=5)
    toks = mx.random.randint(0, 120, (1, 36), key=mx.random.key(6))

    def run():
        cache = ref.make_cache()
        out = mx.concatenate([ref(toks[:, :20], cache=cache), ref(toks[:, 20:], cache=cache)], axis=1)
        real(out)
        return out

    evals, real = [], mx.eval
    whole = run()
    monkeypatch.setattr(ink, "MAX_SCORES", 72)  # (36 keys: two queries a block in the second chunk)
    monkeypatch.setattr(ink.mx, "eval", lambda *a, **k: evals.append(1) or real(*a, **k))
    in_turn = run()
    monkeypatch.setattr(ink.mx, "eval", lambda *a, **k: None)  # (as before: every block in one evaluation)
    at_once = run()
    monkeypatch.undo()
    assert len(evals) >= 8 and bool(mx.array_equal(in_turn, at_once)) and _close(in_turn, whole)


def test_quantized_sink_and_dynamic_conv_weights_match_reference():
    """Models with quantized sink_proj and dynamic k/v conv weight_proj (e.g. 4-bit MLX quants) dequantize in _Consts."""
    ref = _model(loop=False, seed=29, experts="", fused=False)
    fused = _model(loop=False, seed=29, experts="", fused=False)
    def pred(p, mod):
        return isinstance(mod, nn.Linear) and p.endswith(("sink_proj", "weight_proj"))
    nn.quantize(ref, group_size=64, bits=4, class_predicate=pred)
    nn.quantize(fused, group_size=64, bits=4, class_predicate=pred)
    mx.eval(ref.parameters(), fused.parameters())
    assert inkling.fuse(fused) == TEXT["num_hidden_layers"]
    toks = mx.random.randint(0, 120, (1, 14), key=mx.random.key(61))
    c_r, c_f = ref.make_cache(), fused.make_cache()
    assert _close(fused(toks[:, :10], cache=c_f), ref(toks[:, :10], cache=c_r))
    for i in range(10, 14):
        assert _close(fused(toks[:, i : i + 1], cache=c_f), ref(toks[:, i : i + 1], cache=c_r)), i


def test_m1_step_skips_slots_with_exact_parity(monkeypatch):
    ref, fused = _model(seed=13, experts="q"), _model(seed=13, experts="q", fused=True)
    seen = []
    real_slots = inkling.once.slots
    a, b = _batch_of_one(ref, [1, 2, 3, 4]), _batch_of_one(fused, [1, 2, 3, 4])
    monkeypatch.setattr(inkling.once, "slots", lambda *args: seen.append(args[0].shape) or real_slots(*args))
    for tok in (10, 20, 30):
        got, want = fused(mx.array([[tok]]), cache=b), ref(mx.array([[tok]]), cache=a)
        assert float(mx.abs(got - want)[..., :120].max()) < 1e-5
    assert seen == []
    assert _close(fused(mx.array([[40, 50]]), cache=b), ref(mx.array([[40, 50]]), cache=a))
    assert len(seen) > 0


def test_batched_loop_message_mix_all_row_counts(monkeypatch):
    ref, fused = _model(seed=21, experts="q"), _model(seed=21, experts="q", fused=True)
    a, b = _batch_of_one(ref, [1, 2, 3, 4]), _batch_of_one(fused, [1, 2, 3, 4])
    calls = []
    real_mix = inkling.mix
    def spy_mix(*args, **kwargs):
        if kwargs.get("shape") is not None:
            calls.append(kwargs["shape"])
        return real_mix(*args, **kwargs)
    monkeypatch.setattr(inkling, "mix", spy_mix)
    assert _close(fused(mx.array([[10]]), cache=b), ref(mx.array([[10]]), cache=a))
    assert _close(fused(mx.array([[20, 30, 40, 50]]), cache=b), ref(mx.array([[20, 30, 40, 50]]), cache=a))
    assert any(s[0] == 1 for s in calls) and any(s[0] == 4 for s in calls)


@pytest.mark.parametrize("rank", [64, 128])
def test_markov_gpu_early_exit_matches_full_prefix(rank, monkeypatch):
    """GPU-side Markov early-exit emits exact prefix up to threshold and zeros skipped steps (K=64 and fast K=128 paths)."""
    monkeypatch.setitem(DRAFT, "markov_rank", rank)
    m = _model(seed=15, experts="q", fused=False, draft=True)
    m.lm_head = nn.QuantizedLinear.from_linear(m.lm_head, group_size=32, bits=8)
    m.mtp.set_dtype(mx.bfloat16)
    mx.eval(m.parameters())
    assert inkling.fuse(m) == TEXT["num_hidden_layers"]
    cache = _batch_of_one(m, [int(t) for t in mx.random.randint(0, 120, (14,), key=mx.random.key(12)).tolist()])
    mx.eval(m(mx.array([[9]]), cache=cache))
    own = cache[len(cache) - 3:]
    full_t, full_p = m.mtp.draft(7, own)
    mx.eval(full_t, full_p)
    ft, fp = full_t.tolist(), full_p.tolist()
    min_cum = fp[0] * fp[1] * 0.999 if len(fp) >= 2 else 0.5
    early_t, early_p = m.mtp.draft(7, own, min_p1=0.0, min_cum=min_cum)
    mx.eval(early_t, early_p)
    et, ep = early_t.tolist(), early_p.tolist()
    cum = 1.0
    for i, (t0, p0) in enumerate(zip(ft, fp)):
        assert et[i] == t0 and abs(ep[i] - p0) < 1e-4
        cum *= p0
        if cum <= min_cum:
            assert all(p == 0.0 for p in ep[i + 1:])
            break
    abort_t, abort_p = m.mtp.draft(7, own, min_p1=0.999999, min_cum=0.0)
    mx.eval(abort_t, abort_p)
    ap = abort_p.tolist()
    if fp[0] <= 0.999999:
        assert abs(ap[0] - fp[0]) < 1e-4 and all(p == 0.0 for p in ap[1:])


@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal kernel")
def test_dflare_mix_norm_parity_and_tail_cap():
    from locals import inkling_draft as idraft
    m = _model(seed=29, experts="q", fused=False, draft=True)
    m.mtp.set_dtype(mx.bfloat16)
    mx.eval(m.parameters())
    assert inkling.fuse(m) == TEXT["num_hidden_layers"]
    drafter = m.mtp
    D = drafter.cfg["hidden_size"]
    ntaps = len(drafter.cfg["target_layer_ids"])
    alpha = drafter._alpha
    for L in (1, 5, 40):
        feats = mx.random.normal((1, L, ntaps, D), key=mx.random.key(29 + L)).astype(mx.bfloat16)
        mx.eval(feats)
        for row, norm in enumerate([l.dflare_norm for l in drafter.layers] + [drafter.markov_head.dflare_norm]):
            r_idx = row if row < len(drafter.layers) else -1
            got = drafter.mix(feats, r_idx, norm)
            ref = norm(mx.sum(feats.astype(mx.float32) * alpha[r_idx][None, None, :, None], axis=2)).astype(feats.dtype)
            mx.eval(got, ref)
            assert mx.array_equal(got, ref)
        c_fast = drafter.make_cache()
        drafter.absorb(feats, c_fast)
        mx.eval(c_fast[0].ink_feats)
        assert c_fast[0].ink_feats.shape[1] == min(L, idraft._INK_FEATS_TAIL)


@pytest.mark.parametrize("packed", [False, True])
def test_draft_attention_left_padding_and_window_cap(packed):
    """Batched DraftAttention respects BatchRotatingKVCache left_padding (unrotated, preallocated, rotated) and window cap."""
    from mlx_lm.models.cache import BatchRotatingKVCache, RotatingKVCache

    from locals import inkling_draft as idraft

    cfg = {**DRAFT, "hidden_size": 32, "num_attention_heads": 4, "num_key_value_heads": 2,
           "head_dim": 8, "sliding_window_size": 12}
    mx.random.seed(51)
    attn = idraft.DraftAttention(cfg, local=True)
    attn.set_dtype(mx.float32)
    mx.eval(attn.parameters())
    if packed:
        attn.pack(quant_bits=0)

    W = cfg["sliding_window_size"]
    ctx0 = mx.random.normal((1, 6, 32), key=mx.random.key(52))
    ctx1 = mx.random.normal((1, 10, 32), key=mx.random.key(53))
    x_blk = mx.random.normal((2, 8, 32), key=mx.random.key(54))

    # Reference single-row unpadded cache for row 0 (6 valid tokens)
    c_ref = RotatingKVCache(max_size=W)
    attn.absorb(ctx0, c_ref)
    want0 = attn(x_blk[:1], c_ref)

    # Case 1: unrotated BatchRotatingKVCache with left_padding=[4, 0] and huge garbage in padding slots [0:4]
    c_b0, c_b1 = RotatingKVCache(max_size=W), RotatingKVCache(max_size=W)
    attn.absorb(ctx0, c_b0)
    attn.absorb(ctx1, c_b1)
    bc = BatchRotatingKVCache.merge([c_b0, c_b1])
    assert bc.left_padding.tolist() == [4, 0]
    bc.keys[0, :, :4, :] = 1e4
    bc.values[0, :, :4, :] = -1e4
    got = attn(x_blk, bc)
    mx.eval(got, want0)
    assert float(mx.abs(got[:1] - want0).max()) < 1e-5

    # Case 2: single-token _update_in_place preallocates keys.shape[2] == W > _offset while left_padding > 0
    c_step_ref = RotatingKVCache(max_size=W)
    for t in range(5):
        attn.absorb(ctx0[:, t : t + 1], c_step_ref)
    bc_step = BatchRotatingKVCache(max_size=W, left_padding=[3, 0])
    pad_ctx = mx.concatenate([mx.full((1, 3, 32), 1e4), ctx0[:, :5]], axis=1)
    ctx_pair = mx.concatenate([pad_ctx, ctx1[:, :8]], axis=0)
    for t in range(8):
        attn.absorb(ctx_pair[:, t : t + 1], bc_step)
    assert bc_step.keys.shape[2] == W and bc_step._offset == 8 and not bc_step.rotated
    bc_step.keys[0, :, :3, :] = 1e4
    bc_step.values[0, :, :3, :] = -1e4
    want_step = attn(x_blk[:1], c_step_ref)
    got_step = attn(x_blk, bc_step)
    mx.eval(got_step, want_step)
    assert float(mx.abs(got_step[:1] - want_step).max()) < 1e-5

    # Case 3: rotated BatchRotatingKVCache still holding positive left_padding for row 0
    extra = mx.random.normal((2, 6, 32), key=mx.random.key(56))
    for t in range(6):
        attn.absorb(extra[:1, t : t + 1], c_step_ref)
        attn.absorb(extra[:, t : t + 1], bc_step)
    assert bc_step.rotated and bc_step.left_padding.tolist()[0] > 0
    want_rot = attn(x_blk[:1], c_step_ref)
    got_rot = attn(x_blk, bc_step)
    mx.eval(got_rot, want_rot)
    assert float(mx.abs(got_rot[:1] - want_rot).max()) < 1e-5

    # Case 4: window cap on non-rewindable vs rewindable absorb
    long_ctx = mx.random.normal((1, 20, 32), key=mx.random.key(57))
    bc_cap = BatchRotatingKVCache(max_size=W, left_padding=[0])
    attn.absorb(long_ctx[:, :10], bc_cap)
    attn.absorb(long_ctx[:, 10:16], bc_cap)
    assert bc_cap.keys.shape[2] == W
    bc_cap.want_states = True
    attn.absorb(long_ctx[:, 16:20], bc_cap)
    assert bc_cap.keys.shape[2] > W
    k_s, v_s = idraft._stored(bc_cap, window=W)
    assert k_s.shape[2] == W and v_s.shape[2] == W
    c_tail = RotatingKVCache(max_size=W)
    attn.absorb(long_ctx[:, :20], c_tail)
    want_cap = attn(x_blk[:1], c_tail)
    got_cap = attn(x_blk[:1], bc_cap)
    mx.eval(got_cap, want_cap)
    assert float(mx.abs(got_cap - want_cap).max()) < 1e-5


def test_ink_feats_retained_on_rewindable_pass():
    """Rewindable passes retain all L > _INK_FEATS_TAIL frames in ink_feats so rewinding preserves draft state."""
    from mlx_lm.models.cache import ArraysCache

    from locals import inkling_draft as idraft

    m = _model(seed=33, experts="q", fused=True, draft=True)
    drafter = m.mtp
    D = drafter.cfg["hidden_size"]
    ntaps = len(drafter.cfg["target_layer_ids"])
    L = idraft._INK_FEATS_TAIL + 8  # 40 > 32
    feats = mx.random.normal((1, L, ntaps, D), key=mx.random.key(71))

    # Non-rewindable caps to _INK_FEATS_TAIL
    c_plain = drafter.make_cache()
    drafter.absorb(feats, c_plain)
    assert c_plain[0].ink_feats.shape[1] == idraft._INK_FEATS_TAIL

    # Rewindable via kwarg or cache want_states retains all L frames
    c_kw = drafter.make_cache()
    drafter.absorb(feats, c_kw, rewindable=True)
    assert c_kw[0].ink_feats.shape[1] == L and bool(mx.array_equal(c_kw[0].ink_feats, feats))

    c_ws = drafter.make_cache()
    c_ws[0].want_states = True
    drafter.absorb(feats, c_ws)
    assert c_ws[0].ink_feats.shape[1] == L and bool(mx.array_equal(c_ws[0].ink_feats, feats))

    # End-to-end target forward (L=40 > 32) + rewind(drop=35) preserves exact draft state of the 5 kept tokens
    prompt = [int(t) for t in mx.random.randint(0, 120, (10,), key=mx.random.key(72)).tolist()]
    pass_toks = [int(t) for t in mx.random.randint(0, 120, (L,), key=mx.random.key(73)).tolist()]
    keep, drop = 5, L - 5
    ref_c, rew_c = _batch_of_one(m, prompt), _batch_of_one(m, prompt)
    mx.eval(m(mx.array([pass_toks[:keep]]), cache=ref_c))
    for c in rew_c:
        if isinstance(c, ArraysCache):
            c.want_states = True
    mx.eval(m(mx.array([pass_toks]), cache=rew_c))
    own = len(rew_c) - len(drafter.layers)
    assert rew_c[own].ink_feats.shape[1] == L
    inkling.rewind(rew_c, drop)
    assert rew_c[own].ink_feats.shape[1] == keep
    want_t, want_p = _draft_state(m, ref_c)
    got_t, got_p = _draft_state(m, rew_c)
    assert got_t == want_t and _close(got_p, want_p, 1e-3)


@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal kernel")
@pytest.mark.parametrize("rank", [64, 128])
@pytest.mark.parametrize("softcap", [0.0, 30.0])
def test_markov_top1_push_ignores_nan_logits(rank, softcap):
    """Fused Markov top1_push_ ignores NaN logits (including index 0) instead of poisoning the reduction."""
    import math

    from locals import inkling_draft as idraft

    V = 256
    mx.random.seed(81 + rank)
    latent = mx.zeros((rank,), dtype=mx.bfloat16)
    w_fp = mx.zeros((V, rank), dtype=mx.bfloat16)
    w_q, scales, biases = mx.quantize(w_fp, group_size=64, bits=8)
    fold_bias = mx.zeros((V,), dtype=mx.bfloat16)

    vals = [float(x) for x in (mx.random.normal((V,), key=mx.random.key(82)) * 0.5).tolist()]
    v_best = 77
    vals[v_best] = 8.0
    nan_indices = (0, 1, 32, 63, 100)
    for idx in nan_indices:
        vals[idx] = float("nan")
    base_row = mx.array(vals, dtype=mx.bfloat16)
    cum_in = mx.array([1.0], dtype=mx.float32)

    tok, prob, cum_out = idraft._markov_fused_step(
        latent, base_row, fold_bias, w_q, scales, biases, 8, softcap, cum_in
    )
    mx.eval(tok, prob, cum_out)
    got_tok, got_prob = int(tok[0].item()), float(prob[0].item())
    assert got_tok == v_best
    assert math.isfinite(got_prob) and got_prob > 0.0

    # Compare against exact float32 softmax over non-NaN vocabulary entries
    finite_logits = mx.array([float(base_row[i].item()) for i in range(V) if i not in nan_indices], dtype=mx.float32)
    if softcap > 0.0:
        finite_logits = softcap * mx.tanh(finite_logits / softcap)
    want_prob = float(mx.exp(mx.max(finite_logits) - mx.logsumexp(finite_logits)).item())
    assert abs(got_prob - want_prob) < 1e-4
