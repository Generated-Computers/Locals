"""Defaults shared by the commands."""

from pathlib import Path

# Short names for the models locals is tested with; any mlx-lm chat model id or
# local path works as well.
MODELS = {
    "qwen3.5-4b": "mlx-community/Qwen3.5-4B-MLX-4bit",
    "qwen3.5-2b": "mlx-community/Qwen3.5-2B-MLX-4bit",
    "gemma-4-e4b": "mlx-community/gemma-4-e4b-it-4bit",
    "lfm2.5-2.6b": "LiquidAI/LFM2.5-2.6B-MLX-4bit",  # 1.6 GB: 8 GB Macs
    "minicpm5-2b": "mlx-community/MiniCPM5-2B-mlx-4Bit",  # 1.4 GB
    "lfm3-1.7b": "LiquidAI/LFM3-1.7B-MLX-4bit",  # 1.0 GB (models/lfm3.py until mlx-lm has it)
    # Recursive's 40B mixture of experts (2.5B active), experts at 3 bits: 17.8 GB, a 24 GB Mac with the GPU limit
    # raised (too_big says how); Recursive's own 4-bit build (RecursiveSI/flint-int4, 22.6 GB) runs on 16 GB Macs too,
    # its experts read from its files as tokens need them (models/flint_streamed.py)
    "flint": "mlx-community/flint-mixed-3-4bit",
    # Qwen3.5-4B with a RISC-V computer compiled into 11 layers before Qwen's, which runs its calc tool exactly
    # (models/qwenputer.py): Qwen's part is qwen3.5-4b's weights; the computer comes from the 18.8 GB checkpoint,
    # converted on first use into a 123 MB pack (its firmware needs the authors' package: models.qwenputer.INSTALL)
    "qwenputer-4b": "divagr1925/Qwen3.5-4B-Qwenputer",
    # the same, its computer also doing work of the Mac's CPU (a toolbox of 60 tools in C, checks of the client's calls
    # and of the numbers an answer copies, notes, a small Python): slower. Not a repository: Qwenputer's (hf_repo)
    "qwenputer-4b-cpu": "divagr1925/Qwen3.5-4B-Qwenputer-CPU",
    # Alibaba's Qwen3.8-27B at 4 bits (16.1 GB: 32 GB Macs and up; a 24 GB Mac with the GPU limit raised loads it and
    # answers, with too little left for long prompts or several requests while other apps are open); also what
    # "qwen3.8" is on a Mac that cannot hold Qwen3.8-Flash-Next (qwen38)
    "qwen3.8-27b": "mlx-community/Qwen3.8-27B-4bit",
}


# Measured on a MacBook Pro with an M2 Pro (16 GB): tokens per second with 8 requests at once, stock
# mlx-lm and locals, 256 tokens each (locals bench measures them on any Mac), and the weights in GB.
MEASURED_M2_PRO = {
    "qwen3.5-4b": {"weights_gb": 2.8, "mlx": 87, "locals": 271},
    "qwen3.5-2b": {"weights_gb": 1.6, "mlx": 188, "locals": 576},
    "gemma-4-e4b": {"weights_gb": 4.8, "mlx": 80, "locals": 224},
    "lfm2.5-2.6b": {"weights_gb": 1.5, "mlx": 144, "locals": 404},
    "minicpm5-2b": {"weights_gb": 1.3, "mlx": 160, "locals": 478},
    "lfm3-1.7b": {"weights_gb": 1.0, "mlx": 207, "locals": 620},
    # (downloads its 18.8 GB checkpoint once, to make the computer from: see models/qwenputer.py)
    "qwenputer-4b": {"weights_gb": 2.95, "download_gb": 21.6, "note": "calc on CPU cores; 155 tps for 8 calc questions on an M2 Pro"},
    "qwenputer-4b-cpu": {"weights_gb": 2.95, "download_gb": 21.6, "note": "60 tools on its computer; 107 tps for 8 calc questions, M2 Pro"},
}
# Models the M2 Pro's 16 GB cannot hold, measured as above on the Mac named ("on")
MEASURED_ELSEWHERE = {
    "flint": {"weights_gb": 16.6, "mlx": 202, "locals": 319, "on": "an M4 Pro (24 GB)"},
    # (no 8 at once: on the M4 Pro's 24 GB with other apps open it has under 5 GB left, and four at once took the Mac
    # to 5% of its memory free)
    "qwen3.8-27b": {"weights_gb": 15.0, "note": "one request at 13 to 15 tps on an M4 Pro (24 GB) at best; made for 32 GB and up"},
}
SHORT = {"qwen3.5-4b": "qwen", "qwen3.5-2b": "qwen3.5-2b", "gemma-4-e4b": "gemma", "lfm2.5-2.6b": "lfm",
         "minicpm5-2b": "minicpm", "lfm3-1.7b": "lfm3", "flint": "flint", "qwenputer-4b": "qwenputer",
         "qwenputer-4b-cpu": "qwenputer-cpu", "qwen3.8-27b": "qwen3.8-27b"}
# Agent tasks done in the end-to-end suite (tests/e2e: real agent tools on real coding tasks, an M2 Pro), the same
# eight for each (OpenCode's four, Hermes's and OpenClaw's two; Qwen3.5-4B also did all 18 with eight tools):
# Gemma 4 E4B repeats itself on the longer ones (the server's loop guard cuts it) and gives up early (2 to 3 of 8).
# LFM3-1.7B thinking (its default): 7 of 8, 15 of 18 with eight tools; with thinking off 4 of 8, 10 of 18.
AGENT_TASKS = {"qwen3.5-4b": (8, 8), "gemma-4-e4b": (3, 8), "lfm3-1.7b": (7, 8)}


def agent_note(model: str) -> str:
    """A line for a model that does poorly as a coding agent (in AGENT_TASKS), else ""."""
    key = next((k for k, v in MODELS.items() if v == model), None)
    done, of = AGENT_TASKS.get(key, (None, None))
    if done is None or done * 2 >= of:
        return ""
    q = AGENT_TASKS["qwen3.5-4b"]
    return (f"note: {SHORT[key]} finished {done} of {of} coding-agent tasks in our tests, qwen {q[0]} of {q[1]}; "
            f"for agents use --model qwen")


def chip() -> str:
    """The Mac's chip ("Apple M2 Pro"), or "" if it cannot be read."""
    import subprocess

    try:
        return subprocess.run(["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True,
                              timeout=5).stdout.strip()
    except Exception:  # noqa: BLE001
        return ""


def memory_gb() -> float:
    """The Mac's memory in GB (0 if it cannot be read)."""
    import subprocess

    try:
        return int(subprocess.run(["/usr/sbin/sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=5).stdout) / 2**30
    except Exception:  # noqa: BLE001
        return 0.0


# GPU memory a model needs next to its weights: the KV cache of a few agents' prompts, the prefill and
# the server's margins. A model whose weights leave less than this does not run: macOS swaps it, or
# Metal stops it (and with it, on a 16 GB Mac, once the whole machine: a GPU driver panic).
HEADROOM_GB = 2.0


def gpu_limit_gb() -> float:
    """The GPU memory MLX may use on this Mac, in GB (0 if unknown)."""
    try:
        import mlx.core as mx

        return mx.device_info()["max_recommended_working_set_size"] / 2**30
    except Exception:  # noqa: BLE001
        return 0.0


def cached_snapshot(model: str, allow_patterns) -> "Path | None":
    """The folder of a model downloaded already (Hugging Face's cache), or None. Without the progress
    bar Hugging Face draws even for a lookup in the cache ("Fetching 9 files" on every start)."""
    from huggingface_hub import snapshot_download
    from huggingface_hub.utils import are_progress_bars_disabled, disable_progress_bars, enable_progress_bars

    quiet = are_progress_bars_disabled()
    disable_progress_bars()
    try:
        return Path(snapshot_download(model, local_files_only=True, allow_patterns=allow_patterns))
    except Exception:  # noqa: BLE001  # not downloaded (or not a repository id)
        return None
    finally:
        if not quiet:
            enable_progress_bars()


STREAMED = {"flint"}  # model types with a build whose experts stay in its files (locals/models/flint_streamed.py)


def streams(config: dict, expert_dtype: "str | None") -> bool:
    """Whether a model runs with its experts read from its files as tokens need them (locals/models/flint_streamed.py),
    from its config.json and the dtype of its experts' weights in the files: Flint's 4-bit build as Recursive exports
    it (RecursiveSI/flint-int4), experts 4-bit affine in groups of 64, the weights stored as bytes ("U8"). Its
    experts stay in the files on any Mac (locals/models/flint.py, for mlx-community's builds, does not load bytes)."""
    if not isinstance(config, dict) or config.get("model_type") not in STREAMED or expert_dtype != "U8":
        return False
    q = config.get("quantization")
    if not isinstance(q, dict) or (q.get("bits"), q.get("group_size"), q.get("mode", "affine")) != (4, 64, "affine"):
        return False
    return not any(isinstance(v, dict) and ".switch_mlp" in k and (v.get("bits"), v.get("group_size"), v.get("mode", "affine"))
                   != (4, 64, "affine") for k, v in q.items())


def streamed(path: Path) -> bool:
    """``streams`` for the model in the folder ``path``; False when it cannot be read."""
    import json
    import struct

    try:
        config = json.loads((path / "config.json").read_text())
        if not isinstance(config, dict) or config.get("model_type") not in STREAMED:
            return False
        for f in sorted(path.glob("*.safetensors")):
            with open(f, "rb") as fh:
                header = json.loads(fh.read(struct.unpack("<Q", fh.read(8))[0]))
            dtype = next((t["dtype"] for n, t in header.items() if ".switch_mlp." in n and n.endswith(".weight")), None)
            if dtype is not None:
                return streams(config, dtype)
        return False
    except (OSError, ValueError, KeyError, TypeError, struct.error):
        return False


def expert_cache_gb() -> float:
    """GPU memory for the experts of a streamed model that are kept between passes: LOCALS_EXPERT_CACHE_GB, else
    40% of what the GPU can use (4.3 GB on a 16 GB Mac). On the M2 Pro (16 GB) with Flint, 4 GB kept 46-51% of
    the experts a token used, 6 GB 57% (3.2 and 3.3 tokens/s), and 7 GB left macOS too little: 1.1 tokens/s."""
    import os

    if os.environ.get("LOCALS_EXPERT_CACHE_GB"):
        return float(os.environ["LOCALS_EXPERT_CACHE_GB"])
    return 0.4 * (gpu_limit_gb() or 10.0)


def expert_ram_gb() -> float:
    """Memory outside the GPU's share for experts a streamed model evicts from its GPU slots (purgeable: macOS
    takes it back before it would swap): LOCALS_EXPERT_RAM_GB, else 0."""
    import os

    try:
        return max(0.0, float(os.environ.get("LOCALS_EXPERT_RAM_GB") or 0))
    except ValueError:
        return 0.0


def _resident_gb(path: Path) -> "float | None":
    """For a model whose experts stay in its files (``streamed``): what stays in GPU memory, its weights without
    the experts (from the files' headers) and the expert cache. None for any other model."""
    import json
    import struct

    try:
        if not streamed(path):
            return None
        total = 0
        for f in path.glob("*.safetensors"):
            with open(f, "rb") as fh:
                header = json.loads(fh.read(struct.unpack("<Q", fh.read(8))[0]))
            total += sum(t["data_offsets"][1] - t["data_offsets"][0] for n, t in header.items()
                         if n != "__metadata__" and ".switch_mlp." not in n)
        return total / 2**30 + expert_cache_gb()
    except (OSError, ValueError, KeyError, struct.error):
        return None


# Qwen 3.8 by the Mac's memory ("qwen3.8"): Qwen3.8-Flash-Next (125B parameters, 6B a token) where its build fits,
# which is a Mac with 128 GB or more (73 GB of weights at 4 bits; at the release's 8, 136 GB, from 256 GB), and
# Qwen3.8-27B at 4 bits on smaller ones. Flash-Next is no repository to download as it is: its build is made on the
# Mac from Alibaba's 185.5 GB release (convert_qwen38; app.fetch_model runs it on first use). "qwen3.8-flash" and
# "qwen3.8-27b" name one of the two on any Mac.
FLASH_FROM_GB = 120.0  # (a Mac sold with 128 GB reports 128)
FLASH_NAMES = ("qwen3.8-flash", "qwen3.8-flash-next")
FLASH_RELEASE = "Qwen/Qwen3.8-Flash-Next-FP8"


def flash_build(gb: "float | None" = None) -> str:
    """The folder of Qwen3.8-Flash-Next's build for a Mac with ``gb`` of memory (this Mac's): the name and the bits
    the converter chooses there, 8 from 256 GB and 4 below; a build of other bits that is there whole, made by
    hand (the faster 4-bit one on a large Mac), where that one is not."""
    gb = memory_gb() if gb is None else gb
    bits = 8 if gb * 2**30 >= 250e9 else 4  # (convert_qwen38.defaults and folder_name, which import MLX)
    models = Path("~/models").expanduser()
    own = models / f"Qwen3.8-Flash-Next-MLX-{bits}bit"
    if not flash_ready(own):
        made = sorted(f for f in models.glob("Qwen3.8-Flash-Next-MLX-*bit") if flash_ready(f))
        if made:
            return str(made[0])
    return str(own)


def is_flash_build(model) -> bool:
    """Whether ``model`` is a folder of Qwen3.8-Flash-Next's build as the converter names it (made or not)."""
    path = Path(str(model)).expanduser()
    return path.name.startswith("Qwen3.8-Flash-Next-MLX-") and path.parent == Path("~/models").expanduser()


def flash_ready(model) -> bool:
    """Whether the build in this folder is whole (the converter writes its config last)."""
    return (Path(str(model)).expanduser() / "config.json").exists()


def qwen38(gb: "float | None" = None) -> str:
    """What "qwen3.8" is on a Mac with ``gb`` of memory (this Mac's): Flash-Next's build from 128 GB, Qwen3.8-27B
    at 4 bits below."""
    gb = memory_gb() if gb is None else gb
    return flash_build(gb) if gb >= FLASH_FROM_GB else MODELS["qwen3.8-27b"]


def flash_bits(model) -> "tuple | None":
    """(the experts' bits, the other large layers') a build's folder name says, None for another name."""
    import re

    m = re.search(r"-MLX-(?:(\d)bit|mixed-(\d)-(\d)bit)$", Path(str(model)).name)
    return None if not m else (int(m[1]), int(m[1])) if m[1] else (int(m[2]), int(m[3]))


def flash_refused(model, gb: "float | None" = None) -> "str | None":
    """Why Flash-Next's build is not made on this Mac (too little memory for it), or None. It names the Qwen 3.8 a
    smaller Mac gets only where that one fits (a 16 GB Mac holds neither: the advice led to a second refusal)."""
    import os

    gb = memory_gb() if gb is None else gb
    if not gb or gb >= FLASH_FROM_GB or os.environ.get("LOCALS_IGNORE_MEMORY"):
        return None
    why = (f"Qwen3.8-Flash-Next needs a Mac with 128 GB of memory or more (73 GB of weights at 4 bits, made from a "
           f"185.5 GB release); this Mac has {gb:.0f} GB.")
    small, limit = MEASURED_ELSEWHERE["qwen3.8-27b"]["weights_gb"], gpu_limit_gb()
    if not limit or small + HEADROOM_GB <= limit:
        return (f"{why} Here --model qwen3.8 is Qwen3.8-27B at 4 bits ({small:.0f} GB of weights), which is also "
                f"--model qwen3.8-27b.")
    if wired_limit_hint(small):  # (a 24 GB Mac as macOS sets it: the GPU may use 16 GB, and the model needs 17)
        return (f"{why} Here --model qwen3.8 is Qwen3.8-27B at 4 bits ({small:.0f} GB of weights), also --model "
                f"qwen3.8-27b: it fits once the GPU may use more of this Mac's memory, and that command says how.")
    return (f"{why} Qwen3.8-27B at 4 bits, the Qwen 3.8 for smaller Macs, does not fit this one either "
            f"({small:.0f} GB of weights; its GPU can use {limit:.1f} GB): --model {short_name(DEFAULT_MODEL)} does.")


# Zyphra's ZAYA1.5-8B-Diffusion (8.8B parameters, 1.3B a token; it drafts for itself: models/zaya.py): no repository
# to download as it is either. Its build (5.9 GB: experts at 4 bits, the rest at 8 or as released) is made on the Mac
# from Zyphra's 19 GB release (convert_zaya; app.fetch_model runs it on first use).
ZAYA_NAMES = ("zaya", "zaya1.5", "zaya-1.5", "zaya1.5-8b", "zaya1.5-8b-diffusion")
ZAYA_RELEASE = "Zyphra/ZAYA1.5-8B-Diffusion"
ZAYA_GB = 5.9


def zaya_build() -> str:
    """The folder of ZAYA1.5-8B-Diffusion's build."""
    return str(Path("~/models").expanduser() / "ZAYA1.5-8B-Diffusion-MLX-mixed-4-8bit")


def is_zaya_build(model) -> bool:
    """Whether ``model`` is the folder of ZAYA1.5-8B-Diffusion's build as the converter names it (made or not)."""
    path = Path(str(model)).expanduser()
    return path.name.startswith("ZAYA1.5-8B-Diffusion-MLX-") and path.parent == Path("~/models").expanduser()


def zaya_ready(model) -> bool:
    """Whether the build in this folder is whole (the converter writes its config last)."""
    return (Path(str(model)).expanduser() / "config.json").exists()


# Thinking Machines' Inkling 2 Mini Base (Inkling 2 Mini before post-training: it continues text, and its release has
# no chat template and no draft model): no repository to download as it is either. Its build (15.6 GB: the experts as
# released or 4-bit, the rest at 8 bits or as released, as Inkling 2 Mini's) is made on the Mac from Thinking
# Machines' 19.5 GB release (convert_inkling --repo; app.fetch_model runs it on first use).
INKLING_BASE_NAMES = ("inkling-base", "inkling-2-mini-base", "inkling2-mini-base", "inkling-mini-base")
INKLING_BASE_RELEASE = "thinkingmachines/Inkling-2-Mini-Base"
INKLING_BASE_GB = 14.5  # (the build's 15.6e9 bytes, in the units of weights_gb)
INKLING_LINK = "model-release.safetensors"  # (convert_inkling.LINK, which imports MLX)


def inkling_base_build() -> str:
    """The folder of Inkling 2 Mini Base's build."""
    return str(Path("~/models").expanduser() / "Inkling-2-Mini-Base-MLX-nvfp4")


def is_inkling_base_build(model) -> bool:
    """Whether ``model`` is the folder of Inkling 2 Mini Base's build as the converter names it (made or not)."""
    path = Path(str(model)).expanduser()
    return path.name == "Inkling-2-Mini-Base-MLX-nvfp4" and path.parent == Path("~/models").expanduser()


def inkling_base_ready(model) -> bool:
    """Whether the build in this folder is whole: the converter writes its config last, and a build that links the
    release's weight file (convert_inkling --link) needs that file where the link says."""
    path = Path(str(model)).expanduser()
    link = path / INKLING_LINK
    return (path / "config.json").exists() and (not link.is_symlink() or link.exists())


# Meta's Muse Glimmer 1.5 (a dense 30B model, every weight read for every token): no repository to download as it
# is either. Its build (14.8 GB: the 4-bit weights Meta trained, their codes unchanged, in MLX's groups) is made on
# the Mac from Meta's 16 GB INT4 release (convert_muse; app.fetch_model runs it on first use). The uncensored one is
# that build with AtomicChat's direction adapter (9 MB; convert_muse --adapter): a folder beside it that links its
# weight files.
MUSE_NAMES = ("muse-glimmer", "muse-glimmer-1.5", "muse-glimmer-1.5-30b", "glimmer", "glimmer-1.5")
MUSE_UNCENSORED_NAMES = tuple(n + "-uncensored" for n in MUSE_NAMES)
MUSE_RELEASE = "meta-models/Muse-Glimmer-1.5-30B-INT4"
MUSE_ADAPTER = "AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF"
MUSE_GB = 13.8  # (the build's 14.8e9 bytes, in the units of weights_gb)
MUSE_ADAPTER_FILE = "model-adapter.safetensors"  # (convert_muse.ADAPTER_FILES, which imports MLX)


def muse_build(uncensored: bool = False) -> str:
    """The folder of Muse Glimmer 1.5's build, or of the one with AtomicChat's adapter."""
    name = "Muse-Glimmer-1.5-30B-Uncensored-INT4-MLX-4bit" if uncensored else "Muse-Glimmer-1.5-30B-INT4-MLX-4bit"
    return str(Path("~/models").expanduser() / name)


def is_muse_build(model) -> bool:
    """Whether ``model`` is the folder of one of Muse Glimmer 1.5's two builds as the converter names them (made or
    not)."""
    path = Path(str(model)).expanduser()
    return path.name in (Path(muse_build()).name, Path(muse_build(True)).name) and path.parent == Path("~/models").expanduser()


def muse_uncensored(model) -> bool:
    """Whether ``model`` is the folder of the build with AtomicChat's adapter."""
    return is_muse_build(model) and Path(str(model)).expanduser().name == Path(muse_build(True)).name


def muse_ready(model) -> bool:
    """Whether the build in this folder is whole: the converter writes its config last, and the build with an
    adapter links the other one's weight files, which have to be where the links say."""
    path = Path(str(model)).expanduser()
    if not (path / "config.json").exists():
        return False
    return all(f.exists() for f in path.glob("model*.safetensors")) and any(path.glob("model-0*.safetensors"))


def _held_bytes(path: Path, f: Path) -> int:
    """The bytes of a weight file a model holds: the file's, or, for the release's file an Inkling build links
    (convert_inkling --link: the experts of 20 layers, of a 19.5 GB file), what the build's config says it uses."""
    if f.name == INKLING_LINK and f.is_symlink():
        import json

        try:
            used = json.loads((path / "config.json").read_text()).get("release_weights") or {}
            if used.get("file") == f.name:
                return int(used["bytes"])
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            pass
    return f.stat().st_size


def is_qwenputer(model) -> bool:
    """Whether ``model`` is Qwenputer, either version (models/qwenputer.py: served by code of its own; every other
    model is not)."""
    name = str(model).rstrip("/").split("/")[-1].lower()
    return name.removesuffix("-cpu") in ("qwen3.5-4b-qwenputer", "qwenputer", "qwenputer-4b")


def qwenputer_cpu(model) -> bool:
    """Whether ``model`` is Qwenputer's version whose computer also does work of the Mac's CPU (qwenputer-cpu)."""
    return is_qwenputer(model) and str(model).rstrip("/").lower().endswith("-cpu")


def hf_repo(model) -> str:
    """The Hugging Face repository a model's files come from: Qwenputer's for both its versions (qwenputer-cpu's id
    names none), else the model itself."""
    return MODELS["qwenputer-4b"] if is_qwenputer(model) else model


def weights_gb(model: str, remote: bool = False) -> "float | None":
    """The model's weights in GB: its local files (a folder, or the Hugging Face cache), else, with
    ``remote``, the sizes Hugging Face lists. None if unknown. A model whose experts stay in its files
    (``streamed``) counts what stays in GPU memory; Qwenputer, Qwen3.5-4B's and its computer's (its 18.8 GB
    checkpoint is only read once, into a pack)."""
    if is_qwenputer(model):
        base = weights_gb(MODELS["qwen3.5-4b"], remote)
        return None if base is None else base + 0.15
    path = Path(model).expanduser()
    if not path.exists():
        path = cached_snapshot(model, ["*.json", "*.safetensors"])
    if path is not None:
        files = list(path.glob("*.safetensors"))
        if files:
            resident = _resident_gb(path)
            return resident if resident is not None else sum(_held_bytes(path, f) for f in files) / 2**30
    if not remote:
        return None
    try:
        from huggingface_hub import HfApi

        info = HfApi().model_info(model, files_metadata=True, timeout=10)
        n = sum(s.size or 0 for s in info.siblings or [] if s.rfilename.endswith(".safetensors") and "/" not in s.rfilename)
        listed = getattr(getattr(info, "safetensors", None), "parameters", None) or {}
        if n and (getattr(info, "config", None) or {}).get("model_type") in STREAMED and "U32" not in listed:
            import json

            from huggingface_hub import hf_hub_download

            # (no weights listed in MLX's 32-bit words: Recursive's bytes, which Hugging Face does not count)
            if streams(json.loads(Path(hf_hub_download(model, "config.json")).read_text()), "U8"):
                return 1.5 + expert_cache_gb()  # (its weights without the experts, about 1.3 GB for Flint at 4 bits)
        return n / 2**30 if n else None
    except Exception:  # noqa: BLE001
        return None


def too_big(model: str, remote: bool = False, weights: "float | None" = None) -> "str | None":
    """Why ``model`` cannot run on this Mac (its weights and HEADROOM_GB exceed the GPU memory), or None.
    LOCALS_IGNORE_MEMORY=1 skips the check. ``weights``: those of a build not made yet, in GB."""
    import os

    if os.environ.get("LOCALS_IGNORE_MEMORY"):
        return None
    w, limit = weights if weights is not None else weights_gb(model, remote), gpu_limit_gb()
    if not w or not limit or w + HEADROOM_GB <= limit:
        return None
    raise_to = wired_limit_hint(w)
    if raise_to:
        return (f"{model} has {w:.1f} GB of weights; this Mac's GPU may use {limit:.1f} GB of its {memory_gb():.0f} GB, macOS's "
                f"default, and the model needs about {HEADROOM_GB:.0f} GB more to run. This Mac has the memory: let the GPU use "
                f"more until the next restart with\n  sudo sysctl iogpu.wired_limit_mb={raise_to}\nand quit large apps first "
                f"(browsers with many tabs). Or choose a smaller model (--model {_smaller(model)}), or set LOCALS_IGNORE_MEMORY=1 "
                f"to try anyway (macOS may swap, or stop the server).")
    return (f"{model} has {w:.1f} GB of weights; this Mac's GPU can use {limit:.1f} GB ({memory_gb():.0f} GB of memory), "
            f"and the model needs about {HEADROOM_GB:.0f} GB more to run. Choose a smaller model (--model {_smaller(model)}), or set "
            f"LOCALS_IGNORE_MEMORY=1 to try anyway (macOS may swap, or stop the server).")


MACOS_GB = 4.0  # memory to leave macOS and the apps a Mac keeps open when the GPU limit is raised


def wired_limit_hint(weights: float) -> int:
    """The GPU limit in MB (``sudo sysctl iogpu.wired_limit_mb=...``) at which a model of ``weights`` GB fits on
    this Mac, when it fits under macOS's default limit only with that raised; 0 if raising it does not help, or
    if it is raised already. macOS gives the GPU about two thirds of a 24 GB Mac (16 GB), and Flint needs 19."""
    import math

    need = weights + HEADROOM_GB + 0.5
    mem, limit = memory_gb(), gpu_limit_gb()
    if not mem or need > mem - MACOS_GB or need <= limit:
        return 0
    return int(math.ceil(need)) * 1024


def _smaller(model: str) -> str:
    """A model to suggest instead of one too big for this Mac: this Mac's default, or the smallest Qwen3.5."""
    return "qwen3.5-2b" if model in (DEFAULT_MODEL, MODELS.get("qwen3.5-4b")) else short_name(DEFAULT_MODEL)


def gguf_hint(model: str, remote: bool = True) -> "str | None":
    """If ``model`` is a GGUF model (a .gguf file, a folder or a Hugging Face repo with .gguf weights and
    no safetensors: llama.cpp's, Ollama's and LM Studio's format), what to use instead: locals runs MLX
    models (MLX reads only GGUF's rare Q4_0/Q8_0 tensors, under llama.cpp's names; mlx-lm loads none).
    The MLX versions of the same model on Hugging Face are named. None for any other model."""
    import re

    path = Path(model).expanduser()
    if path.is_file() or path.is_dir():
        files = [path] if path.is_file() else list(path.glob("*.gguf")) + list(path.glob("*.safetensors"))
        if not any(f.suffix == ".gguf" for f in files) or any(f.suffix == ".safetensors" for f in files):
            return None
        name = (path.stem if path.is_file() else path.name)
    elif remote and "/" in model and model.count("/") == 1:
        try:
            from huggingface_hub import HfApi

            # downloaded already (MLX weights in the cache): no request to Hugging Face, so it starts offline too
            cached = cached_snapshot(model, ["*.json", "*.safetensors"])
            if cached is not None and any(cached.glob("*.safetensors")):
                return None
            names = [s.rfilename for s in HfApi().model_info(model, timeout=10).siblings or []]
        except Exception:  # noqa: BLE001
            return None
        if not any(n.endswith(".gguf") for n in names) or any(n.endswith(".safetensors") for n in names):
            return None
        name = model.split("/")[1]
    else:
        return None
    base = re.sub(r"[-_.]?(i1-)?gguf$", "", name, flags=re.I)
    base = re.sub(r"[-_.](Q\d\w*|IQ\d\w*|F16|BF16|F32)$", "", base, flags=re.I)  # a file's quantization suffix
    found = []
    try:
        from huggingface_hub import HfApi

        for q in dict.fromkeys([base, base.split("_", 1)[-1]]):  # bartowski's "Qwen_Qwen3.5-0.8B"
            found += [m.id for m in HfApi().list_models(search=q, filter="mlx", sort="downloads", limit=12) if m.id not in found]
    except Exception:  # noqa: BLE001
        pass
    # the same model first (its size in the name: by downloads alone, a 9B came before the 4B asked for), then
    # mlx-community's conversions, then 4-bit ones
    want = base.split("_", 1)[-1].lower()
    found.sort(key=lambda mid: (want not in mid.split("/")[-1].lower(), not mid.startswith("mlx-community/"),
                                "4bit" not in mid.lower()))
    see = (f" MLX versions of it: {', '.join(found[:3])} (--model {found[0]})." if found else
           " Look for an MLX version of it on Hugging Face (mlx-community), or convert the original weights with "
           "mlx_lm.convert --hf-path ORIGINAL -q.")
    return f"{model} is a GGUF model (the format of llama.cpp, Ollama and LM Studio); locals runs MLX models.{see}"


def ollama_hint(model: str) -> "str | None":
    """If ``model`` is an Ollama model name (name:tag, no publisher; qwen3.5:4b and the others locals knows are
    taken by model_id), what to use instead: locals runs MLX models from Hugging Face, whose MLX versions of it are
    named, the size of the tag first. None for any other name. (Without it: "Repo id must use alphanumeric chars".)"""
    import re

    if ":" not in model or "/" in model or Path(model).expanduser().exists():
        return None
    name, tag = (model.lower().split(":", 1) + [""])[:2]
    size = tag if tag and tag != "latest" else ""
    names = list(dict.fromkeys([re.sub(r"([a-z])(\d)", r"\1-\2", name), name]))  # llama3.2 is Llama-3.2 there
    found = []
    try:
        from huggingface_hub import HfApi

        # with the size first: by downloads alone, qwen3's first 20 held no 4B (a 27B was named for qwen3:4b)
        for q in ([f"{n}-{size}" for n in names] if size else []) + names:
            found += [m.id for m in HfApi().list_models(search=q, filter="mlx", sort="downloads", limit=20) if m.id not in found]
    except Exception:  # noqa: BLE001
        pass
    if size:  # another size is another model: none of those is named
        found = [m for m in found if re.search(rf"(^|[-_.]){re.escape(size)}([-_.]|$)", m.split("/")[-1].lower())]
    found.sort(key=lambda mid: (not mid.startswith("mlx-community/"), "4bit" not in mid.lower()))
    see = (f" MLX versions of it on Hugging Face: {', '.join(found[:3])} (--model {found[0]})." if found else
           " Look for an MLX version of it on Hugging Face (huggingface.co/mlx-community).")
    return (f"{model} is an Ollama model name; locals runs MLX models from Hugging Face.{see} Or one of locals's own: "
            f"qwen, gemma, lfm, lfm3, minicpm.")


def default_model() -> str:
    """The model for this Mac: Qwen3.5-4B (3 GB of weights, 64k context) from 16 GB of memory up,
    Qwen3.5-2B on a Mac with less (the 4B and its prompt cache do not fit next to macOS in 8 GB)."""
    gb = memory_gb()
    return MODELS["qwen3.5-2b"] if 0 < gb < 12 else MODELS["qwen3.5-4b"]


DEFAULT_MODEL = default_model()
ALIASES = {"qwen": "qwen3.5-4b", "qwen3.5": "qwen3.5-4b", "gemma": "gemma-4-e4b", "gemma4": "gemma-4-e4b",
           "gemma-4": "gemma-4-e4b", "gemma4-e4b": "gemma-4-e4b", "gemma-4-e4b-it": "gemma-4-e4b",
           "lfm": "lfm2.5-2.6b", "lfm2.5": "lfm2.5-2.6b", "minicpm": "minicpm5-2b", "minicpm5": "minicpm5-2b",
           "lfm3": "lfm3-1.7b",
           "flint-40b": "flint", "flint-3bit": "flint", "qwenputer": "qwenputer-4b", "qwenputer-cpu": "qwenputer-4b-cpu"}
MODEL_HELP = ("model: qwen (Qwen3.5-4B, the default from 16 GB of memory), qwen3.5-2b (the default below), gemma (Gemma 4 "
              "E4B), lfm (LFM2.5-2.6B), lfm3 (LFM3-1.7B), minicpm (MiniCPM5-2B), flint (Recursive's Flint, 24 GB Macs and up), qwenputer "
              "(Qwen3.5-4B with a computer in its weights that runs its calc tool), qwenputer-cpu (the same, its computer "
              "also doing CPU work: 60 tools, checks, a small Python; slower), qwen3.8 (Qwen3.8-Flash-Next on a Mac with 128 GB "
              "or more, made from its release on first use; Qwen3.8-27B at 4 bits on smaller ones, 32 GB and up), zaya (Zyphra's "
              "ZAYA1.5-8B-Diffusion, which drafts its own tokens; 5.9 GB, made from its 19 GB release on first use), "
              "inkling-base (Thinking Machines' Inkling 2 Mini Base, which continues text: /v1/completions, no chat; 15.6 GB, "
              "made from its 19.5 GB release on first use, 24 GB Macs and up), muse-glimmer (Meta's Muse Glimmer 1.5, a "
              "dense 30B; 14.8 GB, made from its 16 GB 4-bit release on first use, 24 GB Macs and up) and "
              "muse-glimmer-uncensored (the same with AtomicChat's adapter), or any mlx-lm model id or local path")


def short_name(model: str) -> str:
    """The name a model has in the API (``locals/<short name>``): its repository or folder name without the
    4-bit suffix, in any capitalization ("MiniCPM5-2B-mlx-4Bit" -> "minicpm5-2b"), lower case."""
    import re

    # (and Flint's mixed recipe's bits: flint-mixed-3-4bit is "flint")
    return re.sub(r"(-mlx)?(?<=flint)(-mixed-\d+)?-4bit$|(-mlx)?-4bit$", "", str(model).rstrip("/").split("/")[-1], flags=re.I).lower()


def model_id(name: str) -> str:
    """The model id for a short name (qwen, gemma, qwen3.5-4b, gemma-4-e4b, ..., and Ollama's names for them:
    qwen3.5:4b, gemma4:e4b); a local folder as its
    absolute path (the background server runs elsewhere, and later commands from other folders);
    other names unchanged. A short name wins over a folder of the same name in the current one."""
    name = str(name)  # a Path too, as mlx_lm.load takes
    key = name.strip().lower()
    if ":" in key and key not in ALIASES and key not in MODELS and not Path(name).expanduser().exists():
        ollama = key.removesuffix(":latest").replace(":", "-")  # Ollama's names: qwen3.5:4b, gemma4:e4b, qwen3.5
        if ollama in ALIASES or ollama in MODELS:
            key = ollama
    if key in ("qwen3.8", "qwen-3.8", "qwen3-8") and not Path(name).expanduser().exists():
        return qwen38()  # by this Mac's memory: Flash-Next's build, or the 27B
    if key in FLASH_NAMES and not Path(name).expanduser().exists():
        return flash_build()
    if key in ZAYA_NAMES and not Path(name).expanduser().exists():
        return zaya_build()
    if key in INKLING_BASE_NAMES and not Path(name).expanduser().exists():
        return inkling_base_build()
    if key in MUSE_NAMES + MUSE_UNCENSORED_NAMES and not Path(name).expanduser().exists():
        return muse_build(key in MUSE_UNCENSORED_NAMES)
    if key in ALIASES or key in MODELS:
        return MODELS[ALIASES.get(key, key)]
    path = Path(name).expanduser()
    if path.exists():
        return str(path.absolute())  # links kept (a link to a snapshot folder keeps its own name)
    return name


def build_id() -> str:
    """A fingerprint of the installed locals code (its files' names, sizes and times): a background
    server started before an upgrade, or before an edit, reports another one."""
    import hashlib

    here = Path(__file__).resolve().parent
    h = hashlib.sha1()
    for f in sorted(here.glob("*.py")) + sorted(here.glob("models/*.py")):
        if f.name in ("plan.py", "solve.py"):  # the client side of locals solve: the server does not run them
            continue
        st = f.stat()
        h.update(f"{f.name}:{st.st_size}:{st.st_mtime_ns};".encode())
    return h.hexdigest()[:12]
