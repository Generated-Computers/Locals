"""Meta's Muse Glimmer 1.5 (mlx-lm's ``muse_glimmer``; locals/convert_muse.py, locals/muse_fast.py,
locals/models/muse_glimmer.py) on small random models: the converter against the release's own formula, the build
with a direction adapter against the same model with the adapter's LoRA added to dense weights, the engine against
the plain modules, the reply's messages, and the names."""

import json
import struct

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx.utils import tree_flatten, tree_unflatten
from mlx_lm.models import muse_glimmer as mg

from locals import convert_muse as conv

# (every layer's input a multiple of 256 wide, as the release's groups are; a window short enough to turn)
TEXT = dict(model_type="muse_glimmer_text", vocab_size=320, hidden_size=256, num_hidden_layers=4, intermediate_size=512,
            num_attention_heads=4, num_key_value_heads=2, head_dim=64, sliding_window=8, eos_token_id=199,
            output_multiplier=0.3, final_logit_softcapping=20.0)
PROMPTS = [[9, 40, 77, 150, 23, 68, 31, 12], [14, 15, 16], [101, 7, 88, 43, 9, 61, 5, 33, 120, 54, 18, 76, 91]]


def _dense(seed=0):
    """The model with random float32 weights, every norm's weight away from its default."""
    mx.random.seed(seed)
    m = mg.Model(mg.ModelArgs.from_dict({"model_type": "muse_glimmer", "text_config": TEXT}))
    params = [(k, mx.random.normal(v.shape) * (0.25 if v.ndim > 1 else 0.2)) for k, v in tree_flatten(m.parameters())]
    m.update(tree_unflatten(params))
    mx.eval(m.parameters())
    return m


def _pack(w: np.ndarray):
    """A weight as the release stores it (qat_quantization_spec.json's formula): codes two to a byte, the even column
    in the low half, and a float16 scale and offset for every 256 weights of a row."""
    n, k = w.shape
    g = w.reshape(n, k // 256, 256).astype(np.float32)
    low, high = g.min(-1), g.max(-1)
    span = np.where(high - low > 0, high - low, np.abs(high))
    scale = np.maximum(span / 15.0, 2.0 ** -24).astype(np.float16)
    offset = (low / scale.astype(np.float32)).astype(np.float16)
    q = np.clip(np.rint(g / scale.astype(np.float32)[..., None] - offset.astype(np.float32)[..., None]), 0, 15).astype(np.uint8)
    q = q.reshape(n, k)
    back = ((q.reshape(n, k // 256, 256) + offset.astype(np.float32)[..., None]) * scale.astype(np.float32)[..., None]).reshape(n, k)
    return (q[:, 0::2] | (q[:, 1::2] << 4)).astype(np.uint8), scale, offset, back


def _release(m, folder):
    """Meta's INT4 release of ``m`` in ``folder``, a layer's scales and offsets not always in its codes' file, with
    a vision encoder's tensors the build leaves out. Returns the weights its formula gives, by the build's names."""
    folder.mkdir()
    files, formula = [{}, {}], {}
    for i, (k, v) in enumerate(tree_flatten(m.parameters())):
        name = ("model.language_model." + k[len("model."):]) if k.startswith("model.") else k
        if v.ndim == 1:
            files[i % 2][name] = v.astype(mx.bfloat16)
            formula[name] = np.array(v.astype(mx.bfloat16).astype(mx.float32))
            continue
        packed, scale, offset, back = _pack(np.array(v))
        prefix = name[: -len(".weight")]
        files[i % 2][prefix + ".weight_packed"] = mx.array(packed)
        files[(i // 3) % 2][prefix + ".weight_scale"] = mx.array(scale)
        files[(i // 5) % 2][prefix + ".weight_offset"] = mx.array(offset)
        formula[name] = back
    files.append({"model.vision_tower.layers.0.attn.q_proj.weight_packed": mx.zeros((4, 8), dtype=mx.uint8),
                  "model.vision_projection.weight": mx.zeros((4, 4), dtype=mx.bfloat16)})
    index = {}
    for i, tensors in enumerate(files):
        name = f"model-{i + 1:05d}-of-{len(files):05d}.safetensors"
        mx.save_safetensors(str(folder / name), tensors)
        index.update({k: name for k in tensors})
    (folder / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))
    (folder / "config.json").write_text(json.dumps({
        "model_type": "muse_glimmer", "text_config": TEXT, "vision_config": {},
        "quantization_config": {"bits": 4, "format": "packed", "group_size": 256, "quant_method": "fractional_q4"}}))
    for name in conv.SMALL:
        if not (folder / name).exists():
            (folder / name).write_text("{}" if name.endswith(".json") else "{{ bos_token }}")
    return formula


def _with(m, weights):
    """``m``'s architecture with ``weights`` (by the build's names) as plain float32 layers."""
    out = mg.Model(m.args)
    out.load_weights([(("model." + k[len("model.language_model."):]) if k.startswith("model.language_model.") else k, mx.array(v))
                      for k, v in weights.items()])
    mx.eval(out.parameters())
    return out


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """(the build's folder, the release's formula weights, the random model) made once for the module."""
    tmp = tmp_path_factory.mktemp("muse")
    m = _dense(1)
    formula = _release(m, tmp / "release")
    conv.convert_all(tmp / "build", release=tmp / "release")
    return tmp / "build", formula, m


def test_the_converter_keeps_the_releases_codes(built):
    from mlx_lm.utils import load_model

    out, formula, m = built
    cfg = json.loads((out / "config.json").read_text())
    assert cfg["quantization"] == {"group_size": conv.GS, "bits": 4, "mode": "affine"} and "quantization_config" not in cfg
    assert conv.GS == 128  # (MLX's largest group: half the scales and biases of groups of 64)
    release = out.parent / "release"
    files = sorted(out.glob("model-*.safetensors"))
    assert len(files) == 2  # (the vision encoder's file is not read)
    got = {}
    for f in files:
        got.update(mx.load(str(f)))
    assert not any("vision" in k for k in got)
    packed = {}
    for f in sorted(release.glob("model-*.safetensors")):
        packed.update(mx.load(str(f)))
    for name, want in formula.items():
        if want.ndim == 1:
            assert got[name].dtype == mx.float16 and np.array_equal(np.array(got[name].astype(mx.float32)), want)
            continue
        p = name[: -len(".weight")]
        # the codes' bytes are the release's, eight weights to a 32-bit word
        assert np.array(got[name]).tobytes() == np.array(packed[p + ".weight_packed"]).tobytes()
        assert got[p + ".scales"].shape[1] == want.shape[1] // 128 and got[p + ".scales"].dtype == mx.float16
        back = np.array(mx.dequantize(got[name], got[p + ".scales"], got[p + ".biases"], group_size=128, bits=4).astype(mx.float32))
        step = np.repeat(np.array(packed[p + ".weight_scale"].astype(mx.float32)), 256, axis=1)
        assert float((np.abs(back - want) / step).max()) < 0.02  # (the bias's rounding: a hundredth of a step)
    model, _ = load_model(out)
    assert type(model).__module__ == "mlx_lm.models.muse_glimmer"  # (mlx-lm's own classes load it)
    x = mx.array([PROMPTS[2]])
    ref = _with(m, formula)(x).astype(mx.float32)
    assert float(mx.abs(model(x).astype(mx.float32) - ref).max()) < 0.05 * float(mx.abs(ref).max())
    before = [(f.name, f.stat().st_mtime_ns) for f in files]
    conv.convert_all(out, release=release)  # (a second run finds every file done)
    assert [(f.name, f.stat().st_mtime_ns) for f in sorted(out.glob("model-*.safetensors"))] == before


def test_a_downloaded_release_is_converted_a_file_at_a_time(built, tmp_path, monkeypatch):
    """Without ``--release`` each file is fetched, converted and removed. A layer's scales and offsets that are in
    another file than its codes are kept from a file that is done, or read from a later file fetched early: the
    build is the one made from a folder that holds every file."""
    import shutil

    from locals import convert_qwen4

    whole, _, _ = built
    release, fetched = whole.parent / "release", []

    def fetch(fname, staging, repo=None, rev=None):
        assert (repo, rev) == (conv.REPO, conv.REV)
        fetched.append(fname)
        (tmp_path / "staging").mkdir(exist_ok=True)
        return shutil.copy(release / fname, tmp_path / "staging" / fname)

    monkeypatch.setattr(convert_qwen4, "fetch", fetch)
    out = tmp_path / "build"
    conv.convert_all(out, staging=tmp_path / "staging")
    assert not list((tmp_path / "staging").glob("*.safetensors"))  # (every weight file removed once converted)
    assert not any(f.startswith("model-00003-of") for f in fetched)  # (the vision encoder's file is never fetched)
    assert not list((out / "_convert").glob("*.kept.safetensors"))
    for f in sorted(whole.glob("model-0*.safetensors")):
        a, b = mx.load(str(f)), mx.load(str(out / f.name))
        assert a.keys() == b.keys() and all(mx.array_equal(a[k], b[k]) for k in a)
    assert json.loads((out / "config.json").read_text()) == json.loads((whole / "config.json").read_text())


def test_a_packed_tensor_of_another_shape_is_refused():
    with pytest.raises(ValueError, match="not a packed 4-bit tensor"):
        conv.unpack(mx.zeros((4, 100), dtype=mx.uint8), mx.zeros((4, 1), dtype=mx.float16), mx.zeros((4, 1), dtype=mx.float16))
    with pytest.raises(ValueError, match="do not match"):
        conv.unpack(mx.zeros((4, 128), dtype=mx.uint8), mx.zeros((4, 2), dtype=mx.float16), mx.zeros((4, 2), dtype=mx.float16))


def _gguf(path, meta: dict, tensors: dict):
    """A GGUF file of float32 tensors (llama.cpp's LoRA layout: dimensions innermost first)."""
    def text(s):
        b = s.encode()
        return struct.pack("<Q", len(b)) + b

    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(meta))
    for k, v in meta.items():
        head += text(k) + (struct.pack("<I", 8) + text(v) if isinstance(v, str) else struct.pack("<If", 6, v))
    data, offset = b"", 0
    for name, a in tensors.items():
        a = np.ascontiguousarray(a, dtype=np.float32)
        head += text(name) + struct.pack("<I", a.ndim) + struct.pack("<" + "Q" * a.ndim, *reversed(a.shape)) + struct.pack("<IQ", 0, offset)
        data += a.tobytes() + b"\0" * (-a.nbytes % 32)
        offset = len(data)
    path.write_bytes(head + b"\0" * (-len(head) % 32) + data)


def _adapter(path, weights, arch="muse-glimmer", seed=3):
    """A direction adapter for the model of ``weights``: a unit direction for each place that writes, and A = -d'W."""
    rng = np.random.default_rng(seed)
    tensors, dirs = {}, {}

    def unit():
        d = rng.normal(size=TEXT["hidden_size"]).astype(np.float32)
        return d / np.linalg.norm(d)

    for i in range(TEXT["num_hidden_layers"]):
        for theirs, linear, norm in (("attn_output", "self_attn.o_proj", "post_attention_layernorm"),
                                     ("ffn_down", "mlp.down_proj", "post_feedforward_layernorm")):
            d = unit()
            W = weights[f"model.language_model.layers.{i}.{linear}.weight"]
            tensors[f"blk.{i}.{theirs}.weight.lora_b"] = d[:, None]
            tensors[f"blk.{i}.{theirs}.weight.lora_a"] = -(d @ W)[None, :]
            dirs[f"model.language_model.layers.{i}.{linear}.weight"] = d
    d = unit()
    tensors["token_embd.weight.lora_b"] = d[:, None]
    tensors["token_embd.weight.lora_a"] = -(weights["model.language_model.embed_tokens.weight"] @ d)[:, None]
    dirs["model.language_model.embed_tokens.weight"] = d
    _gguf(path, {"general.architecture": arch, "adapter.type": "lora", "general.name": "test"}, tensors)
    return dirs


def _built_weights(out):
    """The build's own weights, dequantized, by its names."""
    got, back = {}, {}
    for f in sorted(out.glob("model-0*.safetensors")):
        got.update(mx.load(str(f)))
    for k, v in got.items():
        if k.endswith(".scales") or k.endswith(".biases"):
            continue
        p = k[: -len(".weight")]
        back[k] = np.array((mx.dequantize(v, got[p + ".scales"], got[p + ".biases"], group_size=128, bits=4)
                            if p + ".scales" in got else v).astype(mx.float32))
    return back


def test_a_build_with_an_adapter_clears_each_output_of_its_direction(built, tmp_path):
    """The adapter's LoRA, W + B A with A = -d'W, takes the direction d out of what a layer's attention and
    feed-forward write and out of a token's embedding. The build keeps its 4-bit weights and clears each output as
    the model runs: the same logits as the model whose dense weights have the LoRA added."""
    import mlx_lm.utils

    from locals.models import muse_glimmer as directed
    from locals.models import register

    register()
    load_model = mlx_lm.utils.load_model  # (after register(): mlx-lm's, which takes Locals' classes for such a folder)
    base, _, m = built
    weights = _built_weights(base)
    dirs = _adapter(tmp_path / "adapter.gguf", weights)
    out = tmp_path / "with-adapter"
    conv.add_adapter(base, tmp_path / "adapter.gguf", out, log=lambda s: None)
    cfg = json.loads((out / "config.json").read_text())
    assert cfg["adapter"]["kind"] == "direction" and cfg["adapter"]["sites"] == 2 * TEXT["num_hidden_layers"] + 1
    assert all((out / f.name).is_symlink() for f in base.glob("model-0*.safetensors"))
    assert (out / conv.ADAPTER_FILES).stat().st_size < 100_000
    model, _ = load_model(out)
    assert type(model) is directed.Model and type(model).__module__.rsplit(".", 1)[-1] == "muse_glimmer"
    assert isinstance(model.model.embed_tokens, directed.ClearedQuantizedEmbedding)
    assert isinstance(model.layers[0].self_attn.o_proj, nn.QuantizedLinear)  # (its weights are the base build's)
    lora = dict(weights)
    for name, d in dirs.items():
        W = weights[name]
        lora[name] = W - np.outer(W @ d, d) if "embed_tokens" in name else W - np.outer(d, d @ W)
    x = mx.array([PROMPTS[2], PROMPTS[2][::-1]])
    ref = _with(m, lora)(x).astype(mx.float32)
    plain = _with(m, weights)(x).astype(mx.float32)
    got = model(x).astype(mx.float32)
    scale = float(mx.abs(ref).max())
    assert float(mx.abs(got - ref).max()) < 0.03 * scale  # (float16 activations against float32 ones)
    assert float(mx.abs(plain - ref).max()) > 0.2 * scale  # (and the adapter changes the model)
    # the base build is as it was, and still loads as mlx-lm's own model
    again, _ = load_model(base)
    assert type(again).__module__ == "mlx_lm.models.muse_glimmer"
    assert float(mx.abs(again(x).astype(mx.float32) - plain).max()) < 0.03 * scale


def test_an_adapter_of_another_shape_is_refused(built, tmp_path):
    base, _, _ = built
    weights = _built_weights(base)
    _adapter(tmp_path / "other.gguf", weights, arch="inkling2_loop")
    with pytest.raises(ValueError, match="not a LoRA adapter for muse-glimmer"):
        conv.add_adapter(base, tmp_path / "other.gguf", tmp_path / "x", log=lambda s: None)
    wrong = {k: (v + 1.0 if k.endswith("o_proj.weight") else v) for k, v in weights.items()}
    _adapter(tmp_path / "wrong.gguf", wrong)  # (made from other weights: its A is not these weights')
    with pytest.raises(ValueError, match="is not minus its direction times this build's"):
        conv.add_adapter(base, tmp_path / "wrong.gguf", tmp_path / "y", log=lambda s: None)
    _adapter(tmp_path / "ok.gguf", weights)
    with pytest.raises(ValueError, match="is the base build"):
        conv.add_adapter(base, tmp_path / "ok.gguf", base, log=lambda s: None)
    assert not (tmp_path / "x").exists() and not (tmp_path / "y").exists()


# --- the engine ---------------------------------------------------------------------------------------------------

def _quantized(seed=4, group=128):
    m = _dense(seed)
    nn.quantize(m, group_size=group, bits=4)
    m.set_dtype(mx.float16)
    mx.eval(m.parameters())
    return m


def _greedy(m, prompt, n):
    cache = m.make_cache()
    logits = m(mx.array([prompt]), cache=cache)[:, -1]
    out = []
    for _ in range(n):
        t = int(mx.argmax(logits, axis=-1).item())
        out.append(t)
        if t == 199:
            break
        logits = m(mx.array([[t]]), cache=cache)[:, -1]
    return out


def _greedy_scores(m, prompt, n):
    """``_greedy``'s tokens, and the scores each was chosen from (float32)."""
    cache = m.make_cache()
    logits = m(mx.array([prompt]), cache=cache)[:, -1]
    out, scores = [], []
    for _ in range(n):
        row = logits[0].astype(mx.float32)
        t = int(mx.argmax(row).item())
        out.append(t)
        scores.append(row)
        if t == 199:
            break
        logits = m(mx.array([[t]]), cache=cache)[:, -1]
    return out, scores


def _same_to_rounding(got, want, scores):
    """A reply written beside others is the one written alone up to a near-tie: where the two first differ, the
    token chosen alone and the other one were within rounding of each other in the scores alone (a random model's
    ties turn on the last bit, which a batch rounds differently). After that step they go on from different
    tokens and are not compared."""
    for i, (a, b) in enumerate(zip(got, want)):
        if a != b:
            row = scores[i]
            gap = float(row[b] - row[a])
            assert 0 <= gap <= 1e-2 * float(mx.abs(row).max()), (i, a, b, gap)
            return


class _Tok:
    eos_token_ids = [199]

    def decode(self, ids):
        return " ".join(map(str, ids))


def _serve(m, prompts, max_tokens=24, slots=4):
    from mlx_lm.models.cache import LRUPromptCache

    from locals.engine import Controller
    from locals.hybrid_batch import HybridBatchEngine
    from locals.packed import Request

    class Free(Controller):
        eos_ids = [199]

    eng = HybridBatchEngine(m, _Tok(), n_slots=slots, share_prefix=False)
    reqs = [Request(list(p), Free(), max_tokens) for p in prompts]
    for r in reqs:
        r.pend, r.fed = [], []
    waiting = list(reqs)
    eng.serve(lambda block: [waiting.pop(0) for _ in list(waiting)], temp=0.0, lru=LRUPromptCache(max_size=4), lru_key="tiny")
    return reqs, eng


def test_a_layer_in_groups_of_128_is_computed_by_either_kernel(monkeypatch):
    """The build's layers are ``MuseLinear``: MLX's kernel, or ``fragh`` with the scales of groups of 128, where
    that is faster for a number of rows on this GPU. Whichever is chosen, the product is the same to float16's
    rounding, and ``fragh``'s for groups of 128 is its product for groups of 64 bit for bit."""
    from locals import muse_fast, qmv_frag
    from locals.fuse import fuse_model

    m = _quantized(8)
    fuse_model(m)
    lin = m.layers[0].mlp.down_proj
    assert type(lin) is muse_fast.MuseLinear and type(m.lm_head) is muse_fast.MuseLinear and lin.group_size == 128
    N, K = lin.weight.shape[0], lin.weight.shape[1] * 8
    for M in (1, 3, 8, 13):
        x = mx.random.normal((M, K), key=mx.random.key(M)).astype(mx.float16)
        ref = mx.quantized_matmul(x, lin.weight, lin.scales, lin.biases, transpose=True, group_size=128, bits=4).astype(mx.float32)
        tol = 2e-3 * float(mx.abs(ref).max())
        f = qmv_frag.launch_h(M, K, N, mx.float16, 2, 2, 1, GS=128)
        got = f(x, lin.weight, lin.scales, lin.biases)
        assert float(mx.abs(got.astype(mx.float32) - ref).max()) < tol
        f64 = qmv_frag.launch_h(M, K, N, mx.float16, 2, 2, 1)  # (the same weights in groups of 64: each scale twice)
        assert bool(mx.array_equal(got, f64(x, lin.weight, mx.repeat(lin.scales, 2, axis=1), mx.repeat(lin.biases, 2, axis=1))))
        # the layer itself, whichever kernel its timing picks, and with three axes
        for picked in (None, f):
            monkeypatch.setitem(muse_fast._PICKED, (N, K, M), picked)
            assert float(mx.abs(lin(x).astype(mx.float32) - ref).max()) < tol
            assert lin(x.reshape(1, M, K)).shape == (1, M, N)
        monkeypatch.delitem(muse_fast._PICKED, (N, K, M))
    x = mx.random.normal((6, K), key=mx.random.key(9)).astype(mx.float16)
    ref = mx.quantized_matmul(x, lin.weight, lin.scales, lin.biases, transpose=True, group_size=128, bits=4).astype(mx.float32)
    assert float(mx.abs(lin(x).astype(mx.float32) - ref).max()) < 2e-3 * float(mx.abs(ref).max())  # (timed here, then kept)
    assert (N, K, 6) in muse_fast._PICKED
    monkeypatch.setenv("LOCALS_MUSE_KERNELS", "0")
    muse_fast._PICKED.pop((N, K, 7), None)
    assert muse_fast._pick(lin, 7, K) is None  # (MLX's kernel at every number of rows)
    muse_fast._PICKED.pop((N, K, 7), None)
    # a model as wide as the real one is timed as it loads: every shape, every number of rows, no request waits
    monkeypatch.setenv("LOCALS_MUSE_KERNELS", "1")
    monkeypatch.setattr(muse_fast, "_PICKED", {})
    rows = muse_fast.prepare(m)
    shapes = {(mod.weight.shape[0], mod.weight.shape[1] * 8) for _, mod in m.named_modules() if type(mod) is muse_fast.MuseLinear}
    assert set(rows) == shapes and len(shapes) >= 4
    assert all((N, K, M) in muse_fast._PICKED for N, K in shapes for M in range(muse_fast.FIRST_ROWS, muse_fast.MAX_ROWS + 1))
    assert all(muse_fast._PICKED[(N, K, M)] is not None for (N, K), ms in rows.items() for M in ms)
    assert not any(k[2] < muse_fast.FIRST_ROWS for k in muse_fast._PICKED)  # (one and two rows are MLX's)
    # a build in groups of 64 (mlx-community's) keeps mlx's class, which the engine routes and tunes as any model's
    old = _quantized(8, group=64)
    fuse_model(old)
    assert type(old.layers[0].mlp.down_proj) is nn.QuantizedLinear


def test_the_engine_leaves_the_layers_as_loaded_and_scales_the_logits():
    """Nothing of Muse Glimmer's is joined or copied (its feed-forward's two input projections stay two matrices),
    and the engine's logits are the model's own: its output layer's times ``output_multiplier``, then capped."""
    from locals import kernels, muse_fast
    from locals.fuse import fuse_model

    m = _quantized()
    before = {k: id(v) for k, v in tree_flatten(m.parameters())}
    assert muse_fast.is_muse(m) and fuse_model(m) == 0
    assert {k: id(v) for k, v in tree_flatten(m.parameters())} == before
    mlp = m.layers[0].mlp
    assert isinstance(mlp.gate_proj, nn.QuantizedLinear) and isinstance(mlp.up_proj, nn.QuantizedLinear)
    kernels.enable_small_m(True, m)
    lin = m.layers[0].mlp.down_proj
    assert type(lin) is muse_fast.MuseLinear  # (not the tuner's class: its kernels are for groups of 64)
    assert m.prompt_cache_bytes == muse_fast.PROMPT_CACHE_BYTES and m.walk_constraints
    assert not kernels._dense_ok(mx.zeros((200, lin.weight.shape[1] * 8), dtype=mx.float16), lin)  # (no dequantized copy)
    x = mx.array([PROMPTS[0]])
    want = m(x)[:, -1].astype(mx.float32)
    got = kernels.forward_last(m, x, None).astype(mx.float32)
    assert float(mx.abs(got - want).max()) < 1e-3 * float(mx.abs(want).max())
    assert float(mx.abs(want).max()) < 20.0 and kernels.head_check(m) < 0.05
    rows = mx.array([3, 77, 199])
    part = kernels.head_rows(m, m.model(x)[:, -1:], rows).astype(mx.float32)
    assert float(mx.abs(part - want[0][rows]).max()) < 1e-2 * float(mx.abs(want).max())


def test_requests_together_write_what_each_writes_alone(monkeypatch):
    from locals import muse_fast
    from locals.fuse import fuse_model

    # (one kernel for every number of rows: a random model's near-ties turn on the last bit, which the two kernels
    # round differently; the kernels are compared above)
    monkeypatch.setenv("LOCALS_MUSE_KERNELS", "0")
    monkeypatch.setattr(muse_fast, "_PICKED", {})
    for adapter in (False, True):
        m = _quantized(5)
        if adapter:  # (the model with a direction adapter: the same passes, each output cleared)
            from locals.models import muse_glimmer as directed

            args = directed.ModelArgs.from_dict({"model_type": "muse_glimmer", "text_config": TEXT, "adapter": {"kind": "direction"}})
            d = directed.Model(args)
            nn.quantize(d, group_size=128, bits=4)
            rng = np.random.default_rng(6)
            params = dict(tree_flatten(m.parameters()))
            for k, v in tree_flatten(d.parameters()):
                if k.endswith(".direction"):
                    u = rng.normal(size=v.shape).astype(np.float32)
                    params[k] = mx.array(u / np.linalg.norm(u))
            d.load_weights(list(params.items()))
            d.set_dtype(mx.float16)
            m = d
        fuse_model(m)
        alone = [_greedy_scores(m, p, 24) for p in PROMPTS]
        reqs, _ = _serve(m, PROMPTS)
        for r, (want, scores) in zip(reqs, alone):
            _same_to_rounding(r.out, want, scores)
            assert len(r.out) >= 23 or r.out[-1] == 199  # (not cut short: the token limit or the end token)


def test_other_models_are_not_sent_here():
    from mlx_lm.models import qwen3_5

    from locals import kernels, muse_fast

    text = dict(model_type="qwen3_5_text", hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                num_key_value_heads=2, head_dim=16, vocab_size=128, linear_num_value_heads=4, linear_num_key_heads=2,
                linear_key_head_dim=16, linear_value_head_dim=16, full_attention_interval=2, tie_word_embeddings=True)
    other = qwen3_5.Model(qwen3_5.ModelArgs.from_dict({"model_type": "qwen3_5", "text_config": text}))
    assert not muse_fast.is_muse(other) and not muse_fast.is_muse(other.language_model)
    lin = nn.QuantizedLinear(256, 64, bias=False, group_size=64, bits=4)
    assert "_locals_quantized_prefill" not in vars(lin)
    # another model's layers in groups of 128 stay MLX's own (only fuse_model's branch for this model makes them Muse's)
    kernels.enable_small_m(True, other)
    assert not any(isinstance(mod, muse_fast.MuseLinear) for _, mod in other.named_modules())
    out = mx.ones((1, 4))
    assert bool(mx.all(kernels.post_logits(other.language_model, out) == out))  # (no multiplier for another model)


# --- the names, the reply's messages ----------------------------------------------------------------------------------

def test_the_names_are_the_builds_folders(tmp_path, monkeypatch):
    from locals import defaults

    monkeypatch.setenv("HOME", str(tmp_path))
    build, uncensored = defaults.muse_build(), defaults.muse_build(True)
    assert build == str(tmp_path / "models" / "Muse-Glimmer-1.5-30B-INT4-MLX-4bit") == str(tmp_path / "models" / conv.BUILD)
    assert uncensored == str(tmp_path / "models" / conv.ADAPTER_BUILD)
    for name in ("muse-glimmer", "Muse-Glimmer-1.5", "muse-glimmer-1.5-30b", "glimmer"):
        assert defaults.model_id(name) == build and defaults.model_id(name + "-uncensored") == uncensored
    assert defaults.is_muse_build(build) and defaults.is_muse_build(uncensored) and not defaults.muse_ready(build)
    assert defaults.muse_uncensored(uncensored) and not defaults.muse_uncensored(build)
    assert not defaults.is_muse_build(defaults.MODELS["qwen3.5-4b"])
    assert defaults.short_name(build) == "muse-glimmer-1.5-30b-int4"
    assert defaults.short_name(uncensored) == "muse-glimmer-1.5-30b-uncensored-int4"
    assert defaults.MUSE_ADAPTER_FILE == conv.ADAPTER_FILES and defaults.MUSE_RELEASE == conv.REPO
    assert defaults.MUSE_ADAPTER == conv.ADAPTER_REPO


def test_the_builds_are_made_on_first_use(tmp_path, monkeypatch, capsys):
    """The first command that names the model makes its build with the converter; the one with AtomicChat's adapter
    makes that build first where it is not there; a Mac whose GPU cannot hold the model is told so before the
    download."""
    import subprocess

    from locals import app, defaults

    monkeypatch.setenv("HOME", str(tmp_path))
    build, uncensored, ran = defaults.muse_build(), defaults.muse_build(True), []
    monkeypatch.setattr(defaults, "gpu_limit_gb", lambda: 21.0)
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: ran.append(cmd) or subprocess.CompletedProcess(cmd, 0))
    app.fetch_model(build)
    assert ran[0][1:] == ["-m", "locals.convert_muse", "--out", build]
    assert "14.4 GB" in capsys.readouterr().out
    ran.clear()
    app.fetch_model(uncensored)
    assert [c[1:] for c in ran] == [["-m", "locals.convert_muse", "--out", build],
                                    ["-m", "locals.convert_muse", "--adapter", "atomicchat", "--base", build, "--out", uncensored]]
    assert "9 MB" in capsys.readouterr().out
    monkeypatch.setattr(defaults, "gpu_limit_gb", lambda: 10.7)
    monkeypatch.setattr(defaults, "memory_gb", lambda: 16.0)
    with pytest.raises(SystemExit, match="13.8 GB of weights"):
        app.fetch_model(build)
    assert len(ran) == 2


TEMPLATE = ("{%- set reasoning_effort_map = {'low': 8, 'medium': 32, 'high': 256, 'xhigh': 512} -%}"
            "<|start|>assistant to=self<|message|>x<|eom|><atem:function_calls>")
CALL = ('<atem:function_calls>\n<atem:invoke name="get_weather">\n<atem:parameter name="city">Paris</atem:parameter>\n'
        '<atem:parameter name="days">3</atem:parameter>\n</atem:invoke>\n</atem:function_calls>')
TOOLS = [{"type": "function", "function": {"name": "get_weather", "parameters": {
    "type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}}}}]


def test_a_replys_messages_are_its_reasoning_its_text_and_its_calls():
    from locals import formats, oai

    fmt = formats.detect_from_template(TEMPLATE)
    assert fmt.name == "muse_glimmer" and formats.detect_from_template("<tool_call>").name != "muse_glimmer"
    assert formats.reasoning_efforts(TEMPLATE) == ["low", "medium", "high", "xhigh"]
    assert formats.effort_for("none", formats.reasoning_efforts(TEMPLATE)) == "low"  # (thinking off: its least effort)
    assert formats.reasoning_efforts("{% if reasoning_effort not in ['low', 'high'] %}") == ["low", "high"]  # (as before)
    answer = " to=self<|message|>It asks for a capital.<|eom|><|start|>assistant to=user<|message|>Paris."
    assert oai.parse_reply(answer, None, fmt=fmt, thinking=False)[:2] == ("It asks for a capital.", "Paris.")
    assert oai.parse_reply(" to=user<|message|>Paris.", TOOLS, fmt=fmt, thinking=False) == ("", "Paris.", [])
    called = (" to=self<|message|>Call it.<|eom|><|start|>assistant to=commentary<|message|>Checking.<|eom|>"
              "<|start|>assistant to=get_weather<|message|>" + CALL)
    reasoning, content, calls = oai.parse_reply(called + "<|eom|><|start|>assistant to=get_weather<|message|>"
                                                + CALL.replace("Paris", "Rome"), TOOLS, fmt=fmt, thinking=False)
    assert (reasoning, content) == ("Call it.", "Checking.")
    assert [json.loads(c["function"]["arguments"]) for c in calls] == [{"city": "Paris", "days": 3}, {"city": "Rome", "days": 3}]
    assert fmt.count_complete(called) == 1 and fmt.cut_after(called + "<|eom|>more", 1) == called + "<|eom|>"
    assert fmt.parse_calls(" to=get_weather<|message|>" + CALL.replace("</atem:invoke>", "")) == []  # (a call cut short)
    value = CALL.replace("Paris", "a </atem:invoke> b")
    assert fmt.parse_calls(" to=get_weather<|message|>" + value)[0][1]["city"] == "a </atem:invoke> b"
    # a reply cut inside a header has no content (the header was shown raw), and plain text is text
    for cut in (" to=self<|message|>T<|eom|><|start|>assistant to=us", " to=self<|message|>T<|eom|><|start|>", " to=us"):
        assert fmt.split(oai.split_reasoning(cut, fmt, False)[1])[0] == ""
    assert fmt.split("Hello to=x")[0] == "Hello to=x"


def test_a_reply_streams_as_its_reasoning_then_its_text():
    from locals import formats, oai

    fmt = formats.detect_from_template(TEMPLATE)

    def stream(text, calls=True):
        s, events = oai.ReplyStream(False, fmt, calls=calls), []
        for i in range(1, len(text) + 1):
            events += s.feed(text[:i])
        return ("".join(d for k, d in events if k == "reasoning"), "".join(d for k, d in events if k == "content"), s)

    for lead in (" ", ""):  # (the first header with the space the template writes, or without)
        r, c, _ = stream(lead + "to=self<|message|>Think.<|eom|><|start|>assistant to=user<|message|>Paris.")
        assert (r, c) == ("Think.", "Paris.")
        assert stream(lead + "to=user<|message|>Paris.", calls=False)[:2] == ("", "Paris.")
    r, c, s = stream(" to=self<|message|>T<|eom|><|start|>assistant to=commentary<|message|>Checking.<|eom|>"
                     "<|start|>assistant to=get_weather<|message|>" + CALL)
    assert (r, c) == ("T", "") and s.mode == "tool" and s.unsent("Checking.") == "Checking."  # (held for the whole reply)
    assert stream(" to=get_weather<|message|>" + CALL)[:2] == ("", "")
    assert stream("Plain text.")[:2] == ("", "Plain text.")
