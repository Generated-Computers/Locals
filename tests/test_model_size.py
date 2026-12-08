"""A model whose weights do not fit next to the GPU memory a server needs is refused before its
download and before loading (no model)."""

import locals.defaults as d


def test_too_big_names_the_sizes(monkeypatch, tmp_path):
    (tmp_path / "model.safetensors").write_bytes(b"\0" * 1024)
    monkeypatch.delenv("LOCALS_IGNORE_MEMORY", raising=False)
    monkeypatch.setattr(d, "gpu_limit_gb", lambda: 10.7)
    monkeypatch.setattr(d, "weights_gb", lambda m, remote=False: 15.0)
    msg = d.too_big("mlx-community/Qwen3.8-27B-4bit", remote=True)
    assert msg and "15.0 GB" in msg and "10.7 GB" in msg and "LOCALS_IGNORE_MEMORY" in msg
    monkeypatch.setattr(d, "weights_gb", lambda m, remote=False: 2.8)
    assert d.too_big("mlx-community/Qwen3.5-4B-MLX-4bit") is None


def test_too_big_tells_how_to_raise_the_gpu_limit_where_the_memory_is_there(monkeypatch):
    """A 24 GB Mac gives the GPU 16 GB by default; Flint (16.6 GB) runs once that is raised, so the message says
    how, instead of only naming a smaller model. Where raising it would leave macOS too little, it does not."""
    monkeypatch.delenv("LOCALS_IGNORE_MEMORY", raising=False)
    monkeypatch.setattr(d, "weights_gb", lambda m, remote=False: 16.6)
    monkeypatch.setattr(d, "gpu_limit_gb", lambda: 16.0)
    monkeypatch.setattr(d, "memory_gb", lambda: 24.0)
    msg = d.too_big("mlx-community/flint-mixed-3-4bit")
    assert "sudo sysctl iogpu.wired_limit_mb=20480" in msg and "LOCALS_IGNORE_MEMORY" in msg
    monkeypatch.setattr(d, "gpu_limit_gb", lambda: 20.0)  # raised already
    assert d.too_big("mlx-community/flint-mixed-3-4bit") is None
    monkeypatch.setattr(d, "gpu_limit_gb", lambda: 10.7)
    monkeypatch.setattr(d, "memory_gb", lambda: 16.0)
    assert "sysctl" not in d.too_big("mlx-community/flint-mixed-3-4bit")


def test_unknown_size_or_override_is_not_refused(monkeypatch):
    monkeypatch.setattr(d, "gpu_limit_gb", lambda: 10.7)
    monkeypatch.setattr(d, "weights_gb", lambda m, remote=False: None)
    assert d.too_big("some/model") is None
    monkeypatch.setattr(d, "weights_gb", lambda m, remote=False: 40.0)
    monkeypatch.setenv("LOCALS_IGNORE_MEMORY", "1")
    assert d.too_big("some/model") is None


def test_weights_of_a_local_folder(tmp_path):
    (tmp_path / "model-00001-of-00002.safetensors").write_bytes(b"\0" * (1 << 20))
    (tmp_path / "model-00002-of-00002.safetensors").write_bytes(b"\0" * (1 << 20))
    (tmp_path / "config.json").write_text("{}")
    assert abs(d.weights_gb(str(tmp_path)) - 2 / 1024) < 1e-9


def test_a_gguf_model_is_named_as_such(tmp_path, monkeypatch):
    import huggingface_hub

    class NoHub:  # offline: no MLX versions to name
        def list_models(self, **kw):
            return []

    monkeypatch.setattr(huggingface_hub, "HfApi", NoHub)
    f = tmp_path / "Qwen3.5-4B-Q4_K_M.gguf"
    f.write_bytes(b"GGUF")
    assert "is a GGUF model" in d.gguf_hint(str(f)) and "mlx_lm.convert" in d.gguf_hint(str(f))
    assert "is a GGUF model" in d.gguf_hint(str(tmp_path))  # a folder of .gguf files
    (tmp_path / "model.safetensors").write_bytes(b"")
    assert d.gguf_hint(str(tmp_path)) is None  # MLX weights there too
    assert d.gguf_hint("mlx-community/Qwen3.5-4B-MLX-4bit", remote=False) is None


def test_a_gguf_model_is_pointed_at_the_mlx_version_of_the_same_size(tmp_path, monkeypatch):
    """By downloads alone, a 4B GGUF was pointed at lmstudio-community/Qwen3.5-9B-MLX-4bit."""
    import huggingface_hub
    from types import SimpleNamespace

    class Hub:  # Hugging Face's answer, most downloaded first
        def list_models(self, **kw):
            return [SimpleNamespace(id=i) for i in ("lmstudio-community/Qwen3.5-9B-MLX-4bit", "someone/Qwen3.5-4B-mlx-8bit",
                                                    "mlx-community/Qwen3.5-4B-MLX-4bit")]

    monkeypatch.setattr(huggingface_hub, "HfApi", Hub)
    f = tmp_path / "Qwen3.5-4B-Q4_K_M.gguf"
    f.write_bytes(b"GGUF")
    assert "(--model mlx-community/Qwen3.5-4B-MLX-4bit)" in d.gguf_hint(str(f))


def test_ollamas_names_for_the_models():
    """Someone coming from Ollama types its names: qwen3.5:4b, gemma4:e4b, qwen3.5 (its latest)."""
    assert d.model_id("qwen3.5:4b") == d.MODELS["qwen3.5-4b"] and d.model_id("qwen3.5:2b") == d.MODELS["qwen3.5-2b"]
    assert d.model_id("gemma4:e4b") == d.MODELS["gemma-4-e4b"] and d.model_id("qwen3.5:latest") == d.MODELS["qwen3.5-4b"]
    assert d.model_id("llama3.2:3b") == "llama3.2:3b"  # not one of these: as given (and refused with a reason)


def test_qwen38_is_the_model_the_mac_holds(monkeypatch, tmp_path):
    """"qwen3.8" is Qwen3.8-Flash-Next's build on a Mac with 128 GB or more (at the release's 8 bits from 256 GB,
    as the converter chooses) and Qwen3.8-27B at 4 bits on a smaller one; each has a name of its own on any Mac."""
    monkeypatch.setenv("HOME", str(tmp_path))
    small = d.MODELS["qwen3.8-27b"]
    for gb, want in ((16, small), (24, small), (64, small), (96, small), (128, "Qwen3.8-Flash-Next-MLX-4bit"),
                     (192, "Qwen3.8-Flash-Next-MLX-4bit"), (256, "Qwen3.8-Flash-Next-MLX-8bit"), (512, "Qwen3.8-Flash-Next-MLX-8bit")):
        monkeypatch.setattr(d, "memory_gb", lambda gb=gb: float(gb))
        got = d.model_id("qwen3.8")
        assert got == (want if want == small else str(tmp_path / "models" / want)), (gb, got)
        assert d.model_id("Qwen3.8") == got and d.model_id("qwen3.8-27b") == d.model_id("qwen3.8:27b") == small
        assert d.model_id("qwen3.8-flash") == d.flash_build() and d.is_flash_build(d.model_id("qwen3.8-flash"))
        assert d.is_flash_build(got) == (gb >= 128) and not d.flash_ready(got)
    # the converter's own choice of bits and folder name, which the table repeats without importing MLX
    from locals import convert_qwen38 as c

    for gb in (24, 128, 256, 512):
        assert d.flash_build(gb) == str(tmp_path / "models" / c.folder_name(*c.defaults(gb * 2**30)))
        assert d.flash_bits(d.flash_build(gb)) == c.defaults(gb * 2**30)
    assert d.flash_bits("~/models/Qwen3.8-Flash-Next-MLX-mixed-8-4bit") == (8, 4) and d.flash_bits(small) is None
    # a build of other bits made by hand, whole, is the one used until the Mac's own is made
    fast = tmp_path / "models" / "Qwen3.8-Flash-Next-MLX-4bit"
    fast.mkdir(parents=True)
    assert d.flash_build(512).endswith("-8bit")  # (no config yet: a conversion that was stopped)
    (fast / "config.json").write_text("{}")
    assert d.flash_build(512) == str(fast) and d.flash_ready(fast)
    (tmp_path / "models" / "Qwen3.8-Flash-Next-MLX-8bit").mkdir()
    (tmp_path / "models" / "Qwen3.8-Flash-Next-MLX-8bit" / "config.json").write_text("{}")
    assert d.flash_build(512).endswith("-8bit")
    assert d.short_name(small) == "qwen3.8-27b" and "qwen3.8" in d.MODEL_HELP


def test_flash_next_is_made_on_first_use_where_it_fits(monkeypatch, tmp_path, capsys):
    """On a Mac that holds it, the first command that names it runs the converter (a process of its own, the folder
    and bits the name says); a whole build is left alone; a Mac too small is told what "qwen3.8" is there."""
    import pytest

    import locals.app as app

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("LOCALS_IGNORE_MEMORY", raising=False)
    monkeypatch.setattr(app, "_load_saved", lambda: {})
    ran = []

    def run(cmd, **kw):
        ran.append(cmd)
        out = tmp_path / "models" / "Qwen3.8-Flash-Next-MLX-8bit"
        out.mkdir(parents=True, exist_ok=True)
        (out / "config.json").write_text("{}")
        return type("R", (), {"returncode": 0})()

    monkeypatch.setattr(app.subprocess, "run", run)
    monkeypatch.setattr(d, "memory_gb", lambda: 512.0)
    model = d.model_id("qwen3.8")
    app.fetch_model(model)
    assert len(ran) == 1 and ran[0][1:4] == ["-m", "locals.convert_qwen38", "--out"] and ran[0][4] == model
    assert ran[0][5:] == ["--expert-bits", "8", "--bits", "8"] and "185.5 GB" in capsys.readouterr().out
    monkeypatch.setattr(d, "too_big", lambda m, remote=False: None)
    monkeypatch.setattr(d, "gguf_hint", lambda m, remote=True: None)
    app.fetch_model(model)  # made: nothing runs
    assert len(ran) == 1
    monkeypatch.setattr(app.subprocess, "run", lambda cmd, **kw: type("R", (), {"returncode": 1})())
    with pytest.raises(SystemExit) as e:  # the converter refused (no disk): its own words are above this line
        app.fetch_model(str(tmp_path / "models" / "Qwen3.8-Flash-Next-MLX-4bit"))
    assert "qwen3.8-27b" in str(e.value)
    monkeypatch.setattr(d, "memory_gb", lambda: 24.0)
    monkeypatch.setattr(d, "gpu_limit_gb", lambda: 20.0)
    assert d.model_id("qwen3.8") == d.MODELS["qwen3.8-27b"]
    with pytest.raises(SystemExit) as e:  # (a build not made: one that is there is measured like any folder)
        app.check_model(str(tmp_path / "models" / "Qwen3.8-Flash-Next-MLX-mixed-8-4bit"))
    assert "128 GB" in str(e.value) and "24 GB" in str(e.value) and "qwen3.8-27b" in str(e.value)


def test_flash_next_refused_names_the_27b_only_where_it_fits(monkeypatch):
    """A Mac under 128 GB that asks for Flash-Next is told what to use instead: Qwen3.8-27B where its 15 GB of weights
    fit, with the GPU's limit to raise first where that is what it takes, and the Mac's own default where they do
    not (a 16 GB Mac was sent to "--model qwen3.8", which refused it again)."""
    monkeypatch.delenv("LOCALS_IGNORE_MEMORY", raising=False)
    build = "~/models/Qwen3.8-Flash-Next-MLX-4bit"

    def said(gb, limit):
        monkeypatch.setattr(d, "memory_gb", lambda: gb)
        monkeypatch.setattr(d, "gpu_limit_gb", lambda: limit)
        return d.flash_refused(build)

    fits = said(32.0, 21.3)
    assert "this Mac has 32 GB" in fits and "--model qwen3.8 is Qwen3.8-27B at 4 bits (15 GB of weights)" in fits
    assert fits.endswith("which is also --model qwen3.8-27b.")
    raised = said(24.0, 16.0)  # macOS's default on 24 GB: 15 + 2 GB do not fit under 16, and do once it is raised
    assert "qwen3.8-27b" in raised and "once the GPU may use more" in raised and d.wired_limit_hint(15.0) == 18 * 1024
    assert said(24.0, 20.0).endswith("which is also --model qwen3.8-27b.")
    for gb, limit in ((16.0, 10.7), (8.0, 5.3), (18.0, 12.0)):
        small = said(gb, limit)
        assert "does not fit this one either" in small and "--model qwen3.8" not in small and "qwen3.8-27b" not in small
        assert small.endswith(f"--model {d.short_name(d.DEFAULT_MODEL)} does.")
    assert "16 GB of weights" not in fits + raised + small
    assert said(128.0, 96.0) is None and said(512.0, 384.0) is None
    monkeypatch.setenv("LOCALS_IGNORE_MEMORY", "1")
    assert said(16.0, 10.7) is None


def test_an_ollama_name_is_pointed_at_its_mlx_version(monkeypatch):
    """An Ollama name locals does not know failed with "Repo id must use alphanumeric chars" (its download)."""
    import huggingface_hub
    from types import SimpleNamespace

    class Hub:
        def list_models(self, search, **kw):
            assert search.startswith(("llama-3.2", "llama3.2"))
            return [SimpleNamespace(id=i) for i in ("mlx-community/Llama-3.2-1B-Instruct-4bit",
                                                    "someone/Llama-3.2-3B-Instruct-8bit", "mlx-community/Llama-3.2-3B-Instruct-4bit")]

    monkeypatch.setattr(huggingface_hub, "HfApi", Hub)
    why = d.ollama_hint("llama3.2:3b")
    assert "is an Ollama model name" in why and "(--model mlx-community/Llama-3.2-3B-Instruct-4bit)" in why
    assert d.ollama_hint("mlx-community/Qwen3.5-4B-MLX-4bit") is None and d.ollama_hint("qwen") is None


def test_the_name_a_model_has_in_the_api():
    """locals/<name>: the repository or folder name without its 4-bit suffix, in any capitalization."""
    assert d.short_name("mlx-community/Qwen3.5-4B-MLX-4bit") == "qwen3.5-4b"
    assert d.short_name("mlx-community/MiniCPM5-2B-mlx-4Bit") == "minicpm5-2b"
    assert d.short_name("LiquidAI/LFM2.5-2.6B-MLX-4bit") == "lfm2.5-2.6b"
    assert d.short_name("mlx-community/gemma-4-e4b-it-4bit") == "gemma-4-e4b-it"
    assert d.short_name("mlx-community/Qwen3-0.6B-8bit") == "qwen3-0.6b-8bit"  # other precisions keep theirs
    assert d.short_name("/Users/me/models/FrogNano-4B/") == "frognano-4b"
