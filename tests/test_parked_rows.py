"""Parked rows (hybrid_batch: a row stays in the batch and reads nothing while its controller waits, Qwenputer's
reply while its computer makes a run). The fused Gated DeltaNet step's held flags: a held row keeps its conv and
recurrent state, the other rows get the plain step's values, bit for bit."""

import mlx.core as mx
import numpy as np
import pytest

from locals.gdn_kernel import gdn_decode


def test_held_rows_keep_their_state_the_others_step_as_ever():
    Hk, Hv, Dk, Dv, KC, B = 16, 32, 128, 128, 4, 5
    C = 2 * Hk * Dk + Hv * Dv
    P = C + Hv * Dv + 2 * Hv
    rnd = np.random.RandomState(0)
    proj = mx.array(rnd.randn(B, 1, P).astype(np.float32)).astype(mx.bfloat16)
    conv = mx.array(rnd.randn(B, KC - 1, C).astype(np.float32)).astype(mx.bfloat16)
    conv_w = mx.array(rnd.randn(C, KC).astype(np.float32) * 0.3).astype(mx.bfloat16)
    A_log = mx.array(rnd.randn(Hv).astype(np.float32) * 0.1)
    dt_bias = mx.array(rnd.randn(Hv).astype(np.float32) * 0.1)
    state = mx.array(rnd.randn(B, Hv, Dv, Dk).astype(np.float32) * 0.1)
    norm_w = mx.array(rnd.randn(Dv).astype(np.float32)).astype(mx.bfloat16)
    args = (proj, conv, conv_w, A_log, dt_bias, state, norm_w, Hk, Hv, Dk, Dv)
    y0, c0, s0 = gdn_decode(*args)
    held = [0, 1, 0, 0, 1]
    y1, c1, s1 = gdn_decode(*args, held=mx.array(held, dtype=mx.int32))
    mx.eval(y0, c0, s0, y1, c1, s1)
    f = lambda a: np.array(a.astype(mx.float32))  # noqa: E731
    for b, h in enumerate(held):
        if h:
            assert np.array_equal(f(c1[b]), f(conv[b])) and np.array_equal(f(s1[b]), f(state[b]))
            assert not f(y1[b]).any()
        else:
            for a, z in ((y1, y0), (c1, c0), (s1, s0)):
                assert np.array_equal(f(a[b]), f(z[b]))


# -- the engine: a parked row goes on as if it had read its span at once ------------------------------------------------

MODEL = "mlx-community/Qwen3.5-4B-MLX-4bit"
PROMPTS = ["Write a short paragraph about lighthouses.", "List five prime numbers and say why each is prime.",
           "Explain what a hash table is in two sentences."]


@pytest.fixture(scope="module")
def rt():
    from huggingface_hub import snapshot_download

    try:
        snapshot_download(MODEL, local_files_only=True)
    except Exception:  # noqa: BLE001
        pytest.skip(f"{MODEL} is not in the local cache")
    from locals.runtime import Runtime

    return Runtime.load(MODEL, tune="off")


def _serve(rt, at, span, park, after=None, wait_s=None):
    """Three requests; the first, once it wrote ``at`` tokens, goes on with ``span``: fed as a forced span (``park``
    False), or parked and let go with it once the other two wrote ``after`` more tokens (or after ``wait_s`` seconds, the
    first request alone). Besides the tokens and the counters: the first request's logits after each number of tokens it
    read in the batch."""
    import threading

    from locals.engine import Controller
    from locals.hybrid_batch import HybridBatchEngine
    from locals.packed import Request

    eng = HybridBatchEngine(rt.model, rt.tokenizer, n_slots=4, share_prefix=False)
    assert eng.can_park()
    eng.parks = park
    state = {"written": None}
    logits, step = {}, {"row": None, "read": 0}
    hold, pick = eng._hold, eng._pick

    def noted_hold(cache, rows, reading=()):  # (before every step of the batch)
        held = hold(cache, rows, reading)
        i = next((i for i, r in enumerate(rows) if r is reqs[0]), None)
        step["row"] = None if i is None or (held and held[i]) else i
        return held

    def noted_pick(y, *a, **k):
        if step["row"] is not None:
            step["read"] += 1
            logits[step["read"] + eng.counters.get("absorbed", 0)] = y[step["row"]].astype(mx.float32)
            step["row"] = None
        return pick(y, *a, **k)

    eng._pick = noted_pick
    if park:
        eng._hold = noted_hold
    else:  # (no row is ever held: the engine doesn't ask)
        launch = eng._launch
        eng._launch = lambda cache, x, g, temp, budget, *a: (noted_hold(cache, budget[0]), launch(cache, x, g, temp, budget, *a))[1]

    class Parks(Controller):
        eos_ids = list(rt.vocab.eos_ids)

        def __init__(self):
            self.n, self.parked, self.ready = 0, False, None

        def accept(self, token):
            self.n += 1
            if self.n == at and park:
                self.parked = True
                if wait_s is not None:
                    threading.Timer(wait_s, lambda: (setattr(self, "ready", list(span)), eng.wake())).start()

        def forced(self, token):
            return (list(span), False) if self.n == at and not park else ([], False)

        def release(self):
            got, self.ready = self.ready, None
            if got is not None:
                self.parked = False
            return got

    class Counts(Controller):
        eos_ids = list(rt.vocab.eos_ids)

        def accept(self, token):
            first = reqs[0].controller  # (the two rows count together: about two tokens a step)
            if first.parked and state["written"] is None:
                state["written"] = 0
            if state["written"] is not None:
                state["written"] += 1
                if state["written"] == after:
                    first.ready = list(span)

    n = 1 if wait_s is not None else len(PROMPTS)
    reqs = [Request(rt.encode_chat(p), Parks() if i == 0 else Counts(), 80) for i, p in enumerate(PROMPTS[:n])]
    for r in reqs:
        r.pend, r.fed = [], []
    sent = [False]

    def source(block):
        if sent[0]:
            return []
        sent[0] = True
        return list(reqs)

    eng.serve(source, temp=0.0)
    return [r.out for r in reqs], eng.counters, logits


def _same_to_rounding(got, ref, logits, ref_logits):
    """The row that parked has its keys at other slots than the reference's, so the GPU may round its attention
    differently: its logits are the reference's to a rounding at every step, and its tokens are the reference's up to
    the first step where two tokens tie (what follows is another text)."""
    t = next((t for t, (a, b) in enumerate(zip(got, ref)) if a != b), None)
    assert t is not None or len(got) == len(ref), f"{len(got)} tokens, the reference has {len(ref)}"
    # (the batch reads the prompt's last token first: its n-th read gives the reply's token n - 1)
    steps = [n for n in sorted(logits.keys() & ref_logits.keys()) if t is None or n - 1 <= t]
    assert steps and (t is None or steps[-1] == t + 1), f"no logits to compare where the tokens part ({t})"
    worst = mx.max(mx.abs(mx.stack([logits[n] - ref_logits[n] for n in steps])), axis=1).tolist()
    assert max(worst) < 0.1, f"token {steps[worst.index(max(worst))] - 1}: a logit is {max(worst):.3f} off"


@pytest.mark.model
@pytest.mark.parametrize("case", ["span shorter than the wait", "span longer than the wait", "no span", "alone"])
def test_a_parked_row_goes_on_as_if_it_read_its_span_at_once(rt, case):
    span = rt.tokenizer.encode(" <tool_response> 1234567 </tool_response> So the result is", add_special_tokens=False)
    kw = {"span shorter than the wait": dict(after=4 * len(span)), "span longer than the wait": dict(after=3),
          "no span": dict(after=6), "alone": dict(wait_s=0.3)}[case]
    if case == "no span":
        span = []
    ref, _, ref_logits = _serve(rt, 12, span, False, **kw)
    got, counters, logits = _serve(rt, 12, span, True, **kw)
    if case == "alone":
        assert got == ref
    else:
        _same_to_rounding(got[0], ref[0], logits, ref_logits)
        assert got[1:] == ref[1:]
    absorbed = counters.get("absorbed", 0)  # (the span read in one pass but its last token, as many as the parked slots)
    if case == "span shorter than the wait":
        assert absorbed == len(span) - 1
    elif case == "span longer than the wait":
        assert 0 < absorbed < len(span) - 1


@pytest.mark.model
def test_a_waiting_request_takes_a_finished_rows_slot_in_place(rt):
    """The parked rows' engine: a request waiting for a slot takes a finished row's in place (its keys and values
    written into the slot, its recurrent states copied), and every request's tokens are the ones it gets without."""
    from locals.engine import Controller
    from locals.hybrid_batch import HybridBatchEngine
    from locals.packed import Request

    class Free(Controller):
        eos_ids = []

    prompts = PROMPTS + ["Name three rivers in Europe.", "What is a prime number?"]

    def serve(parks):
        eng = HybridBatchEngine(rt.model, rt.tokenizer, n_slots=2, share_prefix=False)
        eng.parks = parks
        reqs = [Request(rt.encode_chat(p), Free(), n) for p, n in zip(prompts, (20, 35, 12, 28, 16))]
        for r in reqs:
            r.pend, r.fed = [], []
        sent = [False]

        def source(block):
            if sent[0]:
                return []
            sent[0] = True
            return list(reqs)

        eng.serve(source, temp=0.0)
        return [r.out for r in reqs], eng.counters

    ref, _ = serve(False)
    got, counters = serve(True)
    assert got == ref
    assert counters.get("slots_reused", 0) >= 2


@pytest.mark.model
def test_a_finished_rows_slot_waits_for_the_next_request(rt):
    """A request that comes a step after a row finished (its client's next one) still takes that row's slot in
    place: the slot waits a few steps, held; the tokens are the ones it gets without."""
    from locals.engine import Controller
    from locals.hybrid_batch import HybridBatchEngine
    from locals.packed import Request

    class Free(Controller):
        eos_ids = []

    def serve(parks):
        eng = HybridBatchEngine(rt.model, rt.tokenizer, n_slots=2, share_prefix=False)
        eng.parks = parks
        reqs = [Request(rt.encode_chat(p), Free(), n) for p, n in zip(PROMPTS, (14, 30, 20))]
        for r in reqs:
            r.pend, r.fed = [], []
        sent = [0]

        def source(block):
            if sent[0] == 0:
                sent[0] = 1
                return reqs[:2]
            if sent[0] == 1 and reqs[0].finish:  # (the first is done: the next comes)
                sent[0] = 2
                return reqs[2:]
            return []

        eng.serve(source, temp=0.0)
        return [r.out for r in reqs], eng.counters

    ref, _ = serve(False)
    got, counters = serve(True)
    assert got == ref
    assert counters.get("slots_reused", 0) == 1
