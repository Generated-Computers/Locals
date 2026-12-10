"""Qwen3.8-Flash-Next (the architecture of locals/models/qwen4_moe.py at other sizes, released as 8-bit floats): its
converter on a small stand-in of the release, the kernels its sizes need, and a step replayed by MLX."""

import json
import os
import shutil
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from locals import convert_qwen38 as conv
from locals import moe, qwen4_fast
from locals.models import qwen4_moe as q
from locals.qwen38_standin import Standin, e4m3_codes

TINY = dict(hidden_size=64, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=32,
            linear_num_value_heads=4, linear_num_key_heads=2, linear_key_head_dim=16, linear_value_head_dim=16,
            num_experts_per_tok=2, moe_intermediate_size=64, shared_expert_intermediate_size=64, hc_lowrank=64,
            ple_embed_dim=64, vocab_size=128, eos_token_id=99, bos_token_id=99, indexer_head_dim=16, indexer_budget=8)


def test_an_8_bit_float_is_its_sign_exponent_and_mantissa():
    v = q.e4m3_values()
    assert v[0x38] == 1.0 and v[0x3C] == 1.5 and v[0x40] == 2.0 and v[0xB8] == -1.0 and v[0x7E] == 448.0
    assert v[0x00] == 0.0 and v[0x01] == 2.0 ** -9 and v[0x08] == 2.0 ** -6  # (below 2^-6: steps of 2^-9)
    assert np.isnan(v[0x7F]) and np.isnan(v[0xFF]) and np.isfinite(np.delete(v, [0x7F, 0xFF])).all()
    x = mx.array([0.0, 1.0, -1.5, 448.0, 0.3, -0.001, 3.3, 2.0 ** -9])
    back = v[np.array(e4m3_codes(x))]
    assert np.allclose(back, np.array(x), rtol=0.07, atol=2.0 ** -10)  # (three bits of mantissa)


def test_the_stand_in_has_the_releases_tensors(tmp_path):
    """Every tensor of the real release (its 131 files' headers, kept in tests/data) is in the stand-in made at the
    model's size under the same name, type and shape, and the stand-in has no other: what the converter and the
    model are tested on has the release's layout."""
    import collections
    import re
    from pathlib import Path

    from locals.qwen38_standin import FLASH_NGRAM_SIZES

    def spans(text):
        out = set()
        for part in filter(None, text.split(",")):
            lo, _, hi = part.partition("-")
            out.update(range(int(lo), int(hi or lo) + 1))
        return out

    want = {}
    for line in (Path(__file__).parent / "data" / "qwen38_release_tensors.txt").read_text().splitlines():
        if line and not line.startswith("#"):
            name, kind, shape, layers, experts, parts, count = line.split("|")
            want[(name, kind, shape)] = (spans(layers), experts == "E512", spans(parts), int(count))
    assert sum(v[3] for v in want.values()) == 152089 - 333
    types = {"f8": "F8_E4M3", "table": "F8_E4M3"}
    got = collections.defaultdict(lambda: [set(), collections.defaultdict(set), set(), 0])
    plan = Standin(tmp_path, experts=512, sizes=FLASH_NGRAM_SIZES).plan
    for names in plan.values():
        for name, (kind, shape) in names.items():
            if name.startswith("model.visual."):
                continue
            found = {}

            def note(what):
                def sub(m):
                    found[what] = int(m.group(1))
                    return {"L": ".layers.L.", "E": ".experts.E.", "S": "shard_S."}[what]
                return sub

            pattern = re.sub(r"\.layers\.(\d+)\.", note("L"), name, count=1)
            pattern = re.sub(r"\.experts\.(\d+)\.", note("E"), pattern, count=1)
            pattern = re.sub(r"shard_(\d+)\.", note("S"), pattern, count=1)
            entry = got[(pattern, types.get(kind, "I64" if kind.startswith("i64") else "BF16"), "x".join(map(str, shape)))]
            if "L" in found:
                entry[0].add(found["L"])
            if "E" in found:
                entry[1][found["L"]].add(found["E"])
            if "S" in found:
                entry[2].add(found["S"])
            entry[3] += 1
    made = {k: (v[0], bool(v[1]) and all(e == set(range(512)) for e in v[1].values()), v[2], v[3]) for k, v in got.items()}
    assert set(made) == set(want), (sorted(set(made) - set(want))[:5], sorted(set(want) - set(made))[:5])
    assert made == want


class Stops(Standin):
    """A release whose download fails at one file, once."""

    def __init__(self, *a, fail=None, **k):
        super().__init__(*a, **k)
        self.fail = fail

    def fetch(self, fname):
        if fname == self.fail:
            self.fail = None
            raise OSError("the connection dropped")
        return super().fetch(fname)


def test_the_converter_makes_the_build_the_model_loads(tmp_path):
    """The release's experts, a tensor each of 8-bit floats with a scale a block, across two files a layer, become a
    layer's stacked experts in their order; the n-gram table is the release's bytes; the build says what Locals runs
    it as, and loads. A conversion stopped at a file resumes to the same build."""
    src = Stops(tmp_path / "release", TINY, experts=4, fail="model-00009-of-00020.safetensors")
    with pytest.raises(OSError):
        conv.convert_all(src, tmp_path / "build")
    conv.convert_all(src, tmp_path / "build")
    whole = Standin(tmp_path / "release2", TINY, experts=4)
    conv.convert_all(whole, tmp_path / "again")
    cfg = json.loads((tmp_path / "build/config.json").read_text())
    assert cfg["model_type"] == "qwen4_moe" and cfg["release"]["model_type"] == "qwen4_exp" and "vision_config" not in cfg
    assert cfg["quantization"]["bits"] == 4 and cfg["ngram_table"]["format"] == "e4m3" and cfg["ngram_table"]["dim"] == 4
    assert cfg["quantization"]["language_model.model.layers.0.mlp.gate"]["bits"] == 8
    got, same = {}, {}
    for folder, into in ((tmp_path / "build", got), (tmp_path / "again", same)):
        for f in sorted(folder.glob("model-*.safetensors")):
            into.update(mx.load(str(f)))
    assert set(got) == set(same) and all(bool(mx.array_equal(got[k], same[k])) for k in got)  # (resumed: the same build)
    assert not any(k.startswith("model.visual.") for k in got)
    # a layer's experts, in order, are the release's weights (their bytes' values times their blocks' scales)
    values = q.e4m3_values()
    name = "model.language_model.layers.0.mlp.experts.1.down_proj.weight"
    path = whole.fetch(next(f for f, names in whole.plan.items() if name in names))
    start, tensors = conv.header(path)
    want = values[conv.raw(path, start, tensors[name])] * float(conv.tensor(path, start, tensors[name + "_scale_inv"]).astype(mx.float32)[0, 0])
    p = "model.language_model.layers.0.mlp.switch_mlp.down_proj"
    assert got[p + ".weight"].shape[0] == 4
    back = np.array(mx.dequantize(got[p + ".weight"][1], got[p + ".scales"][1], got[p + ".biases"][1], group_size=64, bits=4).astype(mx.float32))
    assert np.sqrt(((back - want) ** 2).sum() / (want ** 2).sum()) < 0.12  # (4 bits)
    # the n-gram table: the release's bytes, each row read as its values times the table's one scale
    table = np.fromfile(tmp_path / "build/ngram.f8", dtype=np.uint8).reshape(-1, 4)
    path = whole.fetch(next(f for f, names in whole.plan.items() if any("shard_5.weight" in n for n in names)))
    start, tensors = conv.header(path)
    k = next(n for n in tensors if "shard_5.weight" in n)
    part = conv.raw(path, start, tensors[k])
    assert np.array_equal(table[5 * part.shape[0] : 6 * part.shape[0]], part)
    rows = q.NgramTable(tmp_path / "build", cfg["ngram_table"]).rows(np.array([[5 * part.shape[0] + 3, 7]]))
    assert np.allclose(rows[0, 0], values[part[3]] * np.float32(cfg["ngram_table"]["scale"])) and rows.shape == (1, 2, 4)
    from locals.models import register

    register()
    from mlx_lm.utils import load_model  # (after register: the loader that tells the model its folder)

    model, _ = load_model(tmp_path / "build")
    y = model(mx.array([[5, 9, 99, 4, 6, 8, 11, 12, 13]]))
    assert y.shape == (1, 9, 128) and bool(mx.isfinite(y).all())
    assert qwen4_fast.bind_draft(model.language_model, tmp_path / "build")  # (the drafting head's files load too)


def test_a_release_without_a_projection_of_a_layers_experts_is_refused(tmp_path):
    """A projection's experts are stacked when the last of them comes, each projection by itself (in the release a
    layer's gate and up projections are one file's, its down projections the next's): a layer one of whose three
    never comes is said at the end, not left for the model's loading to find."""
    src = Standin(tmp_path / "release", TINY, experts=4)
    for names in src.plan.values():
        for name in [n for n in names if ".layers.1.mlp.experts." in n and ".down_proj." in n and not n.startswith("mtp.")]:
            del names[name]
    with pytest.raises(RuntimeError, match="layers.1.mlp.switch_mlp.down_proj"):
        conv.convert_all(src, tmp_path / "build")


def test_the_bits_a_mac_gets_unasked():
    """The release's own 8 bits for the experts and the other large layers on a Mac with 256 GB of memory or more,
    4 for both on others; a width asked for is kept, and the folder says which."""
    assert conv.defaults(512 * 2**30) == (8, 8) and conv.defaults(256 * 2**30) == (8, 8)
    assert conv.defaults(24 * 2**30) == (4, 4) and conv.defaults(192 * 2**30) == (4, 4)
    assert conv.defaults(512 * 2**30, 4, None) == (4, 8) and conv.defaults(24 * 2**30, None, 8) == (4, 8)
    assert conv.defaults(512 * 2**30, 4, 4) == (4, 4)
    assert conv.folder_name(8, 8) == "Qwen3.8-Flash-Next-MLX-8bit" and conv.folder_name(4, 4) == "Qwen3.8-Flash-Next-MLX-4bit"
    assert conv.folder_name(8, 4) == "Qwen3.8-Flash-Next-MLX-mixed-8-4bit"


RELEASE = os.environ.get("LOCALS_QWEN38_RELEASE")


@pytest.mark.skipif(not RELEASE, reason="LOCALS_QWEN38_RELEASE: a folder with the release's small files and a few of its weight files")
def test_the_releases_own_files(tmp_path):
    """The converter on files of the release itself (the first three weight files the folder has; files 2, 3 and 5
    hold a whole layer's experts and two parts of the n-gram table, 4.4 GB): an expert of the build is its bytes
    decoded by the format's rule (a sign, four bits of exponent, three of mantissa, times its block's scale), a
    tensor kept as stored is the release's, the table's parts are its bytes, and the chat template is read as the
    server reads Qwen3.8's. The conversion ends saying which layers' experts the other files hold."""
    from mlx_lm.tokenizer_utils import load as load_tokenizer

    from locals import formats

    src = Path(RELEASE).expanduser()
    have = sorted(f.name for f in src.glob("model-*.safetensors"))[:3]

    class Some(conv.Folder):
        repo, rev = conv.REPO, conv.REV

        def fetch(self, fname):
            if fname != "model.safetensors.index.json":
                return super().fetch(fname)
            index = json.loads((self.folder / fname).read_text())
            index["weight_map"] = {k: v for k, v in index["weight_map"].items() if v in have}
            (tmp_path / fname).write_text(json.dumps(index))
            return str(tmp_path / fname)

    with pytest.raises(RuntimeError, match="experts are not the model's"):
        conv.convert_all(Some(src), tmp_path / "build", 8, 4)
    out = {}
    for f in sorted((tmp_path / "build").glob("model-0*.safetensors")):
        out.update(mx.load(str(f)))
    experts = kept = parts = 0
    for name in have:
        start, tensors = conv.header(src / name)
        for k, info in tensors.items():
            e = conv.EXPERT.match(k)
            if e and e.group(4) == "weight" and int(e.group(2)) in (0, 511):
                p = e.group(1) + "switch_mlp." + e.group(3)
                if p + ".weight" not in out:
                    continue  # (a projection whose other experts are in a file not here)
                b = np.array(conv.raw(src / name, start, info)).astype(np.int64)
                value = np.where((b >> 3) & 15 == 0, (b & 7) / 8.0 * 2.0**-6, (1 + (b & 7) / 8.0) * 2.0 ** (((b >> 3) & 15) - 7.0))
                scale = np.array(conv.tensor(src / name, start, tensors[k + "_scale_inv"]).astype(mx.float32)).astype(np.float64)
                want = value * np.where(b & 128, -1.0, 1.0) * np.kron(scale, np.ones((128, 128)))
                assert 1e-3 < np.sqrt((want**2).mean()) < 0.1
                i = int(e.group(2))
                back = np.array(mx.dequantize(out[p + ".weight"][i], out[p + ".scales"][i], out[p + ".biases"][i], group_size=64, bits=8).astype(mx.float32))
                assert np.sqrt(((back - want) ** 2).sum() / (want**2).sum()) < 0.02
                experts += 1
            elif conv.NGRAM in k:
                part = int(k.split(conv.NGRAM)[1].split(".")[0])
                a = conv.raw(src / name, start, info)
                table = np.memmap(tmp_path / "build/ngram.f8", dtype=np.uint8, mode="r", shape=(128 * a.shape[0], a.shape[1]))
                assert np.array_equal(table[part * a.shape[0] : (part + 1) * a.shape[0]], a)
                parts += 1
            elif not e and k in out and k.rsplit(".", 1)[0] + ".scales" not in out and not k.endswith(conv.NGRAM_SCALE):
                a = conv.tensor(src / name, start, info)
                a = a.moveaxis(2, 1) if k.endswith("conv1d.weight") and a.shape[-1] != 1 else a
                assert a.dtype == out[k].dtype and bool(mx.array_equal(a, out[k])), k
                kept += 1
    assert experts and kept
    print(f"{experts} experts, {kept} tensors kept as stored, {parts} parts of the n-gram table")
    tok = load_tokenizer(src)
    assert formats.detect(tok).name == "qwen_xml" and formats.thinking_style(tok) == "open"
    assert formats.reasoning_efforts(formats.chat_template(tok)) == ["xhigh", "medium", "low"]
    assert len(getattr(tok, "_tokenizer", tok)) == 248077 and tok.encode("<|im_end|>", add_special_tokens=False) == [248046]
    del out  # (pytest keeps the last three runs' folders: 4 GB each with the build in them)
    shutil.rmtree(tmp_path / "build")


def _experts(D, I, E, K, bits, rows, seed=0):
    from mlx_lm.models.switch_layers import SwitchLinear

    mx.random.seed(seed)
    gu, dn = SwitchLinear(D, 2 * I, E, bias=False), SwitchLinear(I, D, E, bias=False)
    gu.set_dtype(mx.bfloat16), dn.set_dtype(mx.bfloat16)
    gu, dn = gu.to_quantized(group_size=64, bits=bits), dn.to_quantized(group_size=64, bits=bits)
    x = mx.random.normal((rows, D)).astype(mx.bfloat16)
    inds = mx.stack([mx.array(np.random.RandomState(seed + r).permutation(E)[:K].astype(np.uint32)) for r in range(rows)])
    return gu, dn, x, inds


def _rel(a, b):
    a, b = a.astype(mx.float32), b.astype(mx.float32)
    return float(mx.sqrt(mx.sum(mx.square(a - b)) / mx.sum(mx.square(b))))


@pytest.mark.parametrize("D,I,bits,rows", [(2560, 640, 4, 1), (2560, 640, 4, 5), (2560, 640, 8, 2), (2560, 640, 3, 2), (2304, 384, 4, 4)])
def test_the_wide_expert_kernels_are_the_experts(D, I, bits, rows):
    """Qwen3.8-Flash-Next's experts read 2,560 inputs (40 groups of 64 for a simdgroup's 32 lanes) and project down
    from 640 (10 groups, not a power of two): the wide kernels, against the same quantized weights in float32 with
    the activations rounded where the kernels round them."""
    if not mx.metal.is_available():
        pytest.skip("Metal kernels")
    gu, dn, x, inds = _experts(D, I, 12, 10, bits, rows)
    assert moe._up_wide(D) and moe._down_lanes(I, D) == 16 and moe.experts_fit(x, gu, dn, wide=True)
    assert not moe.experts_fit(x, gu, dn)  # (other models' calls: not theirs)
    order = moe.expert_order(inds)
    h = moe.experts_up(x, inds, gu, order)
    ys = moe.experts_down(h, inds, None, dn, order=order, raw=True)
    Wgu = mx.dequantize(gu.weight, gu.scales, gu.biases, group_size=64, bits=bits).astype(mx.float32)
    Wd = mx.dequantize(dn.weight, dn.scales, dn.biases, group_size=64, bits=bits).astype(mx.float32)
    T, hs, outs = mx.bfloat16, [], []
    for r in range(rows):
        for k in range(10):
            e = int(inds[r, k])
            p = (Wgu[e] @ x[r].astype(mx.float32)).astype(T).astype(mx.float32)
            act = (p[:I] * mx.sigmoid(p[:I]).astype(T).astype(mx.float32)).astype(T).astype(mx.float32)
            hs.append((act * p[I:]).astype(T))
            outs.append((Wd[e] @ h[r * 10 + k].astype(mx.float32)).astype(T))
    assert _rel(h, mx.stack(hs)) < 0.01 and _rel(ys, mx.stack(outs)) < 0.01


@pytest.mark.parametrize("dtype,rows,tol", [(mx.float32, 1, 1e-5), (mx.float32, 5, 1e-5), (mx.bfloat16, 3, 0.01)])
def test_a_hyper_connection_of_rank_320_is_its_module(dtype, rows, tol):
    """Five groups of 64 for a stream's eight lanes: the kernel that shares a row's words among them."""
    if not mx.metal.is_available():
        pytest.skip("Metal kernels")
    mx.random.seed(1)
    args = q.TextArgs(hidden_size=2560, hc_lowrank=320)
    ref, fused = q.GatedResidual(args), q.GatedResidual(args)
    fused.update(ref.parameters())
    for m in (ref, fused):
        nn.quantize(m, group_size=64, bits=8)
        m.set_dtype(dtype)
    assert qwen4_fast.fuse_hyper(fused) and fused._bytes == 2
    s = mx.random.normal((1, rows, 4 * 2560)).astype(dtype)
    (x0, w0), (x1, w1) = ref(s), fused(s)
    assert _rel(x1, x0) < tol and _rel(2 * mx.sigmoid(w1.astype(mx.float32) / 4), w0.reshape(w1.shape)) < tol


def test_a_step_replayed_is_the_step(monkeypatch):
    """A few rows' step with a layer's operations replayed by MLX gives the numbers the layer's own code gives: a
    token at a time, a pass of a few tokens taken back, and on."""
    if not mx.metal.is_available():
        pytest.skip("Metal kernels")
    from test_qwen4 import _built

    toks = mx.random.randint(0, 98, (1, 40), key=mx.random.key(7))

    def run(on):
        monkeypatch.setattr(qwen4_fast, "COMPILE", on)
        m = _built(mx.bfloat16, fused=True)
        c, outs = m.make_cache(), []
        outs.append(m(toks[:, :9], c))
        for i in range(9, 14):
            outs.append(m(toks[:, i : i + 1], c))
        m.want_states(c, True)
        outs.append(m(toks[:, 14:18], c))  # (a draft's check: four tokens, three taken back)
        m.rewind(c, 3)
        for i in range(15, 20):
            outs.append(m(toks[:, i : i + 1], c))
        mx.eval(outs)
        return m, outs

    (plain, a), (replayed, b) = run(False), run(True)
    assert all(v is True for k, v in replayed.layers[0].__dict__["_fns"].items() if isinstance(k, tuple) and k[0] != "gdn")
    assert ("gdn", False) in replayed.layers[0].__dict__["_fns"] and ("gdn", True) in replayed.layers[0].__dict__["_fns"]
    assert "feed" in replayed.layers[3].__dict__["_fns"] and "_fns" not in plain.layers[0].__dict__
    for x, y in zip(a, b):
        assert bool(mx.array_equal(x, y))


def test_the_constants_are_measured_on_another_gpu(monkeypatch):
    """qwen4_fast.calibrate: how often the layers are handed over, what a token more in a pass costs."""
    if not mx.metal.is_available():
        pytest.skip("Metal kernels")
    from test_qwen4 import _built

    m = _built(mx.bfloat16, fused=True)
    monkeypatch.delenv("LOCALS_QWEN4_CALIBRATE", raising=False)
    assert m.model.hand_over is True and m.draft_token_cost == qwen4_fast.DRAFT_TOKEN_COST
    found = qwen4_fast.calibrate(m, force=True)
    assert "error" not in found and found["hand_over"] in (0, 1, 2, 4) and int(m.model.hand_over) == found["hand_over"]
    assert 0.05 <= m.draft_token_cost <= 1.0 and m.draft_token_cost == found["draft_token_cost"] or abs(m.draft_token_cost - found["draft_token_cost"]) < 1e-3
    monkeypatch.setenv("LOCALS_QWEN4_CALIBRATE", "0")
    assert qwen4_fast.calibrate(m, force=True) is None
    toks = mx.random.randint(0, 98, (1, 12), key=mx.random.key(3))
    assert bool(mx.isfinite(m(toks, m.make_cache()).astype(mx.float32)).all())


def _same_bits(dtype, fused, slot=True, seed=0):
    """test_qwen4's small model with the shared expert quantized as the routed ones (convert_qwen38's build)."""
    import test_qwen4 as t4

    def bits(path, module):
        got = t4._as_built(path, module)
        return {"bits": 4, "group_size": 64} if got and "switch_mlp" in path else got

    mx.random.seed(seed)
    m = q.TextModel(q.TextArgs(**{**t4.ARGS, **t4.BUILD}))
    nn.quantize(m, class_predicate=bits)
    m.set_dtype(dtype)
    mx.eval(m.parameters())
    for layer in m.layers:
        if "ple" in layer:
            layer.ple.table, layer.ple.consts = t4.Table(), t4.CONSTS
    if fused:
        old, qwen4_fast.SHARED_SLOT = qwen4_fast.SHARED_SLOT, slot
        try:
            assert qwen4_fast.fuse(m) == 4
        finally:
            qwen4_fast.SHARED_SLOT = old
    return m


def test_the_shared_expert_is_a_slot_of_the_experts_kernels():
    """Where a block's shared expert is quantized as its routed experts it is one more slot of their two kernels
    (index: the number of experts; weight: its gate), not two products and an activation of its own: the module's
    numbers to the rounding of bf16, for a token, a few, and rows that share experts."""
    if not mx.metal.is_available():
        pytest.skip("Metal kernels")
    import test_qwen4 as t4

    ref, slot, own = _same_bits(mx.bfloat16, False), _same_bits(mx.bfloat16, True), _same_bits(mx.bfloat16, True, slot=False)
    assert slot.layers[0].mlp._slot and not own.layers[0].mlp._slot
    toks = mx.random.randint(0, 98, (1, 16), key=mx.random.key(6))
    a, b, c = ref.make_cache(), slot.make_cache(), own.make_cache()
    for lo, hi in ((0, 6), (6, 7), (7, 8), (8, 12), (12, 16)):
        want, got, other = ref(toks[:, lo:hi], a), slot(toks[:, lo:hi], b), own(toks[:, lo:hi], c)
        assert t4._near(got, want, 0.08) and t4._near(got, other, 0.08), (lo, hi)
    # the kernels themselves: a shared slot's output is the shared expert's own projection of the same input
    block = slot.layers[0].mlp
    sw, se = block.switch_mlp, block.shared_expert
    rows = mx.random.normal((3, 64)).astype(mx.bfloat16)
    inds, weights, order, gate = qwen4_fast.route(block.route_proj(rows), block.top_k, True)
    assert inds.shape == (3, block.top_k + 1) and inds[:, -1].tolist() == [block.num_experts] * 3
    assert np.allclose(np.array(weights[:, -1]), np.array(gate)) and sorted(order.tolist()) == list(range(inds.size))
    assert [int(inds.reshape(-1)[i]) for i in order.tolist()] == sorted(inds.reshape(-1).tolist())
    h = moe.experts_up(rows, inds, sw.gate_up_proj, order, extra=se.gate_up_proj)
    ys = moe.experts_down(h, inds, weights, sw.down_proj, order=order, raw=True, extra=se.down_proj).reshape(3, block.top_k + 1, 64)
    assert _rel(ys[:, -1], se(rows)) < 0.02
    plain = qwen4_fast.route(block.route_proj(rows), block.top_k)
    assert plain[0].tolist() == inds[:, :-1].tolist() and np.allclose(np.array(plain[1]), np.array(weights[:, :-1]))


def test_the_n_gram_table_at_its_real_size(tmp_path):
    """The release's table is 320,001,536 rows of 160 bytes, 51.2 GB: rows are read at offsets past 2^35, by the
    release's own hashing numbers. (The file here is sparse: three rows written, the rest holes that read as zeros.)"""
    from locals.qwen38_standin import FLASH, FLASH_NGRAM_SIZES

    rows, dim = 128 * 2500012, 160
    with open(tmp_path / "ngram.f8", "wb") as f:
        f.truncate(rows * dim)
    if (tmp_path / "ngram.f8").stat().st_blocks * 512 > (1 << 30):
        pytest.skip("this file system has no sparse files")
    rs = np.random.RandomState(0)
    written = {i: rs.randint(0, 0x7F, size=dim).astype(np.uint8) for i in (0, 123456789, rows - 1)}
    with open(tmp_path / "ngram.f8", "r+b") as f:
        for i, row in written.items():
            f.seek(i * dim)
            f.write(row.tobytes())
    table = q.NgramTable(tmp_path, {"file": "ngram.f8", "format": "e4m3", "scale": 0.0002, "rows": rows, "dim": dim})
    got = table.rows(np.array([[rows - 1, 5, 123456789, 0]]))
    values = q.e4m3_values()
    assert got.shape == (1, 4, dim) and not got[0, 1].any()
    for at, i in ((0, rows - 1), (2, 123456789), (3, 0)):
        assert np.array_equal(got[0, at], values[written[i]] * np.float32(0.0002))
    # the release's hashing numbers: every row asked for is inside the table, and is the reference's
    ple = q.PLE(q.TextArgs(**{k: v for k, v in FLASH.items() if k in q.TextArgs.__dataclass_fields__}))
    sizes = np.array(FLASH_NGRAM_SIZES, dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    mult = np.array([23703573157769, 20109073645365, 8052911324071], dtype=np.int64)
    ple.consts = (mult, offsets, sizes)
    toks = np.array([[248319, 248319, 248319, 7, 248044, 100000, 248319]], dtype=np.int64)
    ids = ple.ids(toks, None)
    assert ids.shape == (1, 7, 16) and ids.min() >= 0 and ids.max() < rows
    bi = (248319 * int(mult[0])) ^ (248319 * int(mult[1]))  # (Python's integers: no 64-bit wrap to hide)
    tri = bi ^ (248319 * int(mult[2]))
    assert tri < 2 ** 63
    assert ids[0, 2].tolist() == [bi % int(sizes[h]) + int(offsets[h]) for h in range(8)] + [tri % int(sizes[h]) + int(offsets[h]) for h in range(8, 16)]
    assert int(offsets[-1] + sizes[-1]) <= rows


@pytest.mark.parametrize("dtype,tol", [(mx.float32, 2e-6), (mx.bfloat16, 0.02)])
def test_a_groups_key_in_one_kernel_is_the_modules(dtype, tol):
    """The indexer's key of a group that ends in a pass (the mean of four raw keys, normed, rotated): the kernel
    against the module's operations, for a token that ends a group, a pass that ends one or two, rows of several
    texts, a text's first tokens, and the pass's mask."""
    if not mx.metal.is_available():
        pytest.skip("Metal kernels")
    from mlx_lm.models.cache import KVCache

    import test_qwen4 as t4

    m = t4._built(dtype, fused=True)
    attn = m.layers[3].self_attn
    plain = super(type(attn), attn)  # (the module's own methods)
    assert type(attn).__name__ == "FusedQwen4Attention" and attn._ikw is not None
    D = attn.indexer.dims
    for before, L, B in ((0, 4, 1), (0, 9, 1), (3, 1, 1), (4, 1, 1), (7, 1, 1), (5, 3, 1), (6, 4, 1), (11, 8, 1), (7, 1, 3), (2, 2, 1), (1, 3, 1)):
        mx.random.seed(before * 31 + L)
        state = KVCache()
        if before:
            old = mx.random.normal((B, 1, before, D)).astype(dtype)
            state.update_and_fetch(old, mx.zeros_like(old))
        raw = mx.random.normal((B, L, D)).astype(dtype)
        first = [before] * B
        want, got = plain._group_values(raw, state, first), attn._group_values(raw, state, first)
        assert got.shape == want.shape == (B, L, D)
        assert float(mx.abs(got.astype(mx.float32) - want.astype(mx.float32)).max()) <= tol * (1 + float(mx.abs(want).max())), (before, L, B)
        ends = [(before + i + 1) % 4 == 0 for i in range(L)]
        assert [bool(mx.any(got[0, i] != 0)) for i in range(L)] == ends
    for first, L in ((0, 3), (5, 4), (9, 2)):
        want, got = plain._plain([first], [0], L, first + L), attn._plain([first], [0], L, first + L)
        assert got.shape == want.shape and bool(mx.array_equal(got, want))
    assert attn._plain([4], [0], 1, 5) is None and attn._plain([4, 4], [0, 0], 2, 6).shape == (2, 1, 2, 6)
