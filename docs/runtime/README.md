# Model runtime and GPU kernels

Part of the [technical documentation](../README.md) of Locals. File and function names refer to the `locals` package.

This part of the package turns a stock mlx-lm model into the model Locals decodes with. It changes how the model computes, not what it computes (`locals/`lm.py`). Loading runs four steps, in the same order in `Runtime.__init__` (`runtime.py`), which also runs `guard_attention` after the first (passes of a query length MLX's attention kernel cannot run on this GPU are split in two), and in `locals.lm.patch` (`lm.patch`):

1. `set_compute_dtype`: with the default `dtype="auto"`, on M1 and M2 GPUs, cast the bf16 arrays (weights, quantization scales and biases) to fp16, unless the model's source is fp16-special, a value exceeds 6.0e4, or the probe check fails; in those cases it stays in bf16.
2. `fuse_model`: concatenate projections that read the same input, and swap in fused layer classes.
3. `enable_small_m`: send the model's 4-bit quantized matmuls through Locals's router.
4. `tune_model`: pick the fastest kernel for each matmul shape and row count. The choice is cached on disk for each GPU architecture.

After these steps, `mx.set_wired_limit` is set to the GPU's `max_recommended_working_set_size`.

## Files

| File | What it holds |
|---|---|
| `runtime.py` | `Runtime` (load, patch, constraint and prompt caches), `set_compute_dtype`, `native_bf16` |
| `lm.py` | Drop-in replacement for mlx-lm: `load`, `patch`, and mlx-lm's `generate`, `stream_generate`, `batch_generate` and `BatchGenerator` re-exported unchanged |
| `fuse.py` | Projection fusion, `FusedAttention`, `FusedFlintAttention`, `FusedMLP`, `FusedGatedDeltaNet`, `FusedGatedAttention`, `FusedHybridBody` |
| `models/` | Architectures the pinned mlx-lm lacks, registered where mlx-lm imports models (`models.register`): Flint, LFM3, Inkling 2, Qwen4 |
| `inkling.py` | Inkling 2's one-token step in kernels: `mix`, `kv_prep`, `attend`, `route`, `act`, `combine` |
| `inkling_experts.py` | Inkling 2's NVFP4 experts read once for the rows that share them (`slots`, `xmm`) |
| `inkling_draft.py` | Inkling 2's bundled draft model: up to 7 tokens ahead in one small pass, its context in caches the target's passes feed |
| `convert_inkling.py` | Inkling 2 Mini's build for a 24 GB Mac from the release, and Inkling 2 Mini Base's (`--repo`) |
| `qwen4_fast.py` | Qwen4's layers in kernels: hyper-connections, router and experts, gated delta projections, attention's heads and the indexer's pick; `bind_draft`, `drafts_ok` |
| `qwen4_draft.py` | Qwen4's drafting head outside the engine: `write` (greedy text with drafts, for measuring) |
| `convert_qwen4.py` | Qwen4-35B-A3B's build for a 24 GB Mac from the release, a file at a time |
| `convert_qwen38.py` | Qwen3.8-Flash-Next's build from its 8-bit float release, a file at a time |
| `qwen38_standin.py` | A stand-in for that release: its files, names, shapes and number formats, random weights |
| `qwen38_check.py` | `python -m locals.qwen38_check`: a Mac's step on the stand-in or a build, and where its time goes |
| `convert_muse.py` | Muse Glimmer 1.5's build from Meta's 4-bit release, its trained codes unchanged, a file at a time; `--adapter`: the build with a direction adapter (AtomicChat's uncensored one) |
| `muse_fast.py` | Muse Glimmer in the engine: nothing copied beside its weights, `MuseLinear` (MLX's kernel or `fragh` for groups of 128, timed as the model loads) |
| `models/muse_glimmer.py` | Muse Glimmer with a direction adapter: mlx-lm's own model, each layer's two outputs and the embedding cleared of the adapter's direction |
| `moe.py` | Flint's mixture-of-experts block: the router and expert kernels, fused expert gate/up |
| `qk_kernel.py` | Per-head q/k RMS norms and RoPE in one kernel (Flint's attention) |
| `qkv.py` | 8-bit keys and values for full-attention layers (`LOCALS_KV_BITS=8`): the attention kernels and the batch cache |
| `kernels.py` | Matmul routing (`enable_small_m`, `_linear_switch`), the dense prefill path, row packing, `qmm_small`, the autotuner and its cache, and output-layer helpers |
| `qmv_multi.py` | The `multi` and `v3` multi-row matrix-vector kernels |
| `qmv_frag.py` | The `frag` and `fragh` kernels, which dequantize straight into 8x8 MMA fragments (`fragh` also for weights in groups of 128, Muse Glimmer's), and `fragq`, which feeds them the weights as 1 + q/16 and applies the scales per group |
| `mma_kernel.py` | `qmm_mma`: MLX's tiled quantized GEMM rebuilt with 8- or 16-row tiles |
| `nax_kernel.py` | The `nax` kernels: 4-bit matmuls of 1 to 32 rows on the M5's neural accelerators (Metal 4 tensor operations) |
| `gdn_kernel.py` | One Metal kernel for a Gated DeltaNet decode step |
| `norm_kernel.py` | Fused residual add + RMS norm, the bits of MLX's add and norm (Flint's layers; switched off for Qwen3.5) |
| `attention.py` | Ragged batch decode attention (present, switched off) |
| `defaults.py` | Model short names, the default model for this Mac, and checks run before a download |
| `presets/` | Shipped tuning results for each GPU architecture |

## Loading: `Runtime` and `locals.lm`

`Runtime.load(path, **kw)` resolves short names with `defaults.model_id` and then calls `mlx_lm.load` (`runtime.Runtime`). The constructor takes these arguments (`runtime.Runtime.__init__`):

| Argument | Default | Meaning |
|---|---|---|
| `fuse` | `True` | Run `fuse_model` |
| `small_m_kernel` | `True` | Passed to `enable_small_m(small_m_kernel, model)`, which always patches the layer classes. True turns on routing (tuned small-row kernels and the dense prefill path) and runs `tune_model`. False keeps MLX's kernels with row packing only, and sets the process-wide switch off for every model patched so far |
| `prompt_cache_bytes` | `2 << 30` | Byte limit of the prompt (KV) cache |
| `dtype` | `"auto"` | Passed to `set_compute_dtype` |
| `tune` | `None` | Tuning mode. Falls back to `LOCALS_TUNE`, then to `"auto"` (`runtime.Runtime.__init__`) |

The server's engine loads with `tune=os.environ.get("LOCALS_TUNE", "background")` instead (`service.BatchService._run_locals`).

After patching, `Runtime` rejects any model without `model.embed_tokens`. It runs the decoder families that have one: Llama, Qwen, Gemma, Mistral, Phi-3 and similar (`runtime.Runtime.__init__`). It then builds the token vocabulary, the byte trie and an `Engine`, plus two caches:

- **Compiled constraints**, least recently used first. The cache holds at most `LOCALS_MAX_COMPILED` entries (default 16) and at most `LOCALS_COMPILED_GB` GB of estimated tables (default 1.5) (`runtime.Runtime.__init__`, `runtime.Runtime._cput`). The limit exists because one token-table constraint takes 60-100 MB on the GPU (a 40-state regex on Qwen3.5's 248k vocabulary). Kept forever, a few dozen of them filled 4-5 GB, and the batch's memory check then admitted one request at a time (`runtime.Runtime.__init__`). Each constraint's device tables are built at compile time, not inside the first request (`runtime._prepare_device_tables`).
- **Prompt cache**: mlx-lm's `LRUPromptCache(max_size=16, max_bytes=prompt_cache_bytes)`. Locals's KV caches never change arrays in place, so a cache hit shares arrays instead of copying them (`runtime.Runtime.__init__`).

`Runtime.sample()` shares the prompt through tree attention, so it needs attention in every layer. It raises an error on models with recurrent layers, such as Qwen3.5 (`runtime.Runtime.sample`).

`locals.lm` is mlx-lm with the model patched. `load(path_or_hf_repo, *args, dtype="auto", tune=None, **kwargs)` calls `mlx_lm.load` and then `patch` (`lm.load`). `patch(model, dtype="auto", fuse=True, kernels=True, tune=None, log=None)` runs the four load steps in place (`lm.py`). `patch` is also exported as `locals.patch` (`__init__.__getattr__`).

## Compute dtype: fp16 or bf16

Apple GPUs before the M3 generation emulate bf16 arithmetic. On those GPUs (architecture `applegpu_g13*` = M1, `applegpu_g14*` = M2), MLX's fp16 kernels run up to 1.7x faster than its bf16 kernels. `native_bf16()` returns False on them (`runtime.native_bf16`). The code comment also notes that on Qwen3.5 checkpoints, fp16 is closer to a float32 run than bf16 is (`runtime.set_compute_dtype`).

`set_compute_dtype(model, dtype="auto")` casts only the bf16 arrays: activation-dtype weights, and quantization scales and biases. float32 arrays such as `A_log` are kept as they are (`runtime.set_compute_dtype`, `runtime.set_compute_dtype`). It returns the dtype in use.

| `dtype` | Behaviour |
|---|---|
| `"auto"` | Cast to fp16 only when all of these hold: the model has bf16 arrays, the GPU has no native bf16, `_fp16_special(model)` is false, and the safety checks below pass. Otherwise stay in bf16 (`runtime.set_compute_dtype`) |
| `"float16"` | Cast with no checks |
| `None` or `"bfloat16"` | No cast (`runtime.set_compute_dtype`) |

Safety checks under `"auto"`:

1. **Range.** If any bf16 array holds a value with magnitude above `6.0e4`, the model stays in bf16. 65504 is fp16's largest finite value, so larger values would become inf (`runtime.set_compute_dtype`; the code comment there claims the cast is exactly reversible below that limit). It is not exact for very small values: fp16 has fewer exponent bits than bf16. That is why a failed probe restores the saved bf16 arrays instead of casting back (`runtime.set_compute_dtype`, `runtime.set_compute_dtype`).
2. **Probe.** A fixed 12-token probe runs before and after the cast. fp16 is kept if the new last-position logits are finite, have the same argmax, and differ by at most `0.05 * max|ref| + 0.5`; failing that, it is kept if a float32 run of the probe (built from the saved bf16 arrays) has fp16's argmax and fp16's largest error against it is no larger than bf16's, the Gemma 4 E4B case (`runtime.set_compute_dtype`). On failure, the saved bf16 arrays themselves are put back, because casting fp16 back to bf16 loses small values (`runtime.set_compute_dtype`).

`_fp16_special` keeps a model in bf16 when the source of its text model's module contains the substring `float16`. The heuristic is meant to catch models that treat fp16 specially. The test also matches `bfloat16`, so any module that mentions bf16 stays in bf16 as well. In the installed mlx-lm 0.32.0 that includes deepseek_v3, deepseek_v32, minimax, mimo_v2_flash and mistral4. Gemma 3 clips every residual add through fp32 in fp16. In bf16 it runs its plain path, which is also faster: 68 against 53 tok/s for Gemma 3 4B on an M2 (`runtime.py`).

The chosen dtype matters downstream. Tuning results are keyed by activation dtype, the `fragh` kernel is fp16-only, and the dense prefill path dequantizes into the activation dtype (see below).

## Projection fusion (`fuse.py`)

q/k/v become one quantized matmul, and gate/up become another. Quantization groups run along the input dimension, so concatenating weights along the output dimension keeps the quantized format exact. Fewer, larger matmuls mean fewer kernel launches per step (less CPU encode time) and better GPU occupancy for the small k/v projections (`fuse.py`).

`_fusable(mods)` requires every module to be a `QuantizedLinear` with the same `(bits, group_size, mode)`, and a bias on all of them or none (`fuse._fusable`, `fuse._same_quant`). For example, mlx-lm's mixed quantization recipes give `v_proj` 6 bits next to 4-bit q/k, and such layers are left unfused. `_concat_quantized` builds the fused layer without calling `QuantizedLinear`'s constructor. The constructor quantizes random weights, which draws from the global random state, and seeded sampling would then differ from mlx-lm's (`fuse.py`).

What `fuse_model(model)` changes in each layer (`fuse.fuse_model`):

| Target | Condition | Result | Models |
|---|---|---|---|
| Attention q/k/v | Class `Attention` from module `qwen2` or `llama`; q/k/v quantized and fusable | `qkv_proj`; class becomes a subclass of `FusedAttention` | Llama, Qwen2-style |
| `GatedDeltaNet` `in_proj_{qkv,z,b,a}` | Has `in_proj_qkv`; all four fusable | `in_proj_all`; `FusedGatedDeltaNet` | Qwen3.5 linear-attention layers |
| `Qwen3NextAttention` q/k/v | Fusable, no biases | `qkv_proj`; `FusedGatedAttention` | Qwen3.5 / Qwen3-Next full-attention layers |
| MLP gate/up | `gate_proj` and `up_proj` quantized, fusable, and `_swiglu_mlp` passes | `gate_up_proj`; `FusedMLP` | SwiGLU MLPs |
| Text model body | `Qwen3_5TextModel` and hidden size divisible by 256 | `FusedHybridBody` | Qwen3.5 (inactive, see below) |

A fused class is a new subclass named `"Fused" + <original name>`, with the fused class first in the method resolution order. The instance keeps all its other attributes (`fuse._fuse_mlp`, `fuse.py`, `fuse.py`, `fuse.py`). `fuse_model` returns a count of the layers it walked.

- `_swiglu_mlp` accepts an MLP class only if two checks pass (`fuse.py`):
  - **Source check:** `__call__` uses `swiglu(` or `silu(`, and no `gelu`, `relu`, `tanh` or `sigmoid(`. Gemma's MLPs use GELU.
  - **Numerical check:** the fused computation on a copy of the layer's own weights must match the original within `0.02 * (1 + max|ref|)` on a `(1, 3, dims)` input. The input comes from a fixed key, not the global random state.

  The verdict is cached per class in `_MLP_KINDS`.
- LFM2 names its MLP `feed_forward`, so `mlp` is `None` and nothing is fused there (`fuse.fuse_model`).
- In `FusedGatedAttention`, the query projection has width `2 * h * hd`: it carries queries and an output gate. The output is multiplied by `sigmoid(gate)` (`fuse.FusedGatedAttention._mix`).
- `FusedGatedDeltaNet` and `FusedGatedAttention` split their `__call__` into three parts: input projection, `_mix`, output projection. With that split, `locals/mixed.py` can run the projections for a batch's decode rows and a new prompt chunk in one pass, so the weights are read once. Only `_mix` runs per group (`fuse.py`, `fuse.py`, `mixed.forward`). `mixed.supported` requires a body with `embed_tokens`, `norm`, `fa_idx` and `ssm_idx`, and layers from module `qwen3_5` or `qwen3_next` with the pre-norm attributes. Each layer's mixer must be an instance of `FusedGatedDeltaNet` (linear layers) or `FusedGatedAttention` (`mixed.py`). The MLP also runs once over both groups (`mixed.forward`).

## Gated DeltaNet decode kernel (`gdn_kernel.py`)

For one decode token, stock mlx-lm runs about fourteen small kernels per linear-attention layer. At batch 1, those launches cost more than their arithmetic (`gdn_kernel.py`). `gdn_decode` does the whole step in one kernel. Each threadgroup owns one (sequence, value head) and runs four stages (`gdn_kernel.py`):

1. conv + silu over the head's q, k and v channels, writing the new conv state
2. RMS-normalize q and k
3. the delta-rule recurrence, with each simdgroup owning `RPS = Dv / NSG` rows of the head's state: 16 rows with Dv = 128 and NSG = 8. Each lane holds a float4 of each row. The module docstring's "per 4 rows" does not match the code.
4. gated RMS norm of the output

The grid is `(32, NSG, B * Hv)` with `NSG=8` (`gdn_kernel.gdn_decode`, `gdn_kernel.gdn_decode`). Rounding to the activation dtype happens at the same points as in mlx-lm, so results match the stock path up to summation order (`gdn_kernel.py`). For S > 1 the state rows stay in registers across steps. A single step streams them instead, which keeps register pressure as in a plain decode kernel (`gdn_kernel.py`). The `states=True` variant (`locals_gdn_step2_states`) also writes the recurrent state after every token, which is needed to rewind a partially accepted draft (`gdn_kernel._kernel`).

`FusedGatedDeltaNet._mix` uses the kernel only when all of these hold (`fuse.py`):

- `USE_GDN_KERNEL` is True (default).
- `S <= _GDN_MAX_S` (4), or up to 16 tokens when `cache.want_states` is set.
- There is no mask, and the cache holds both a conv state and a recurrent state.
- `cache.lengths` is `None`. Ragged padded batches set lengths and take the masked stock path (`hybrid_batch.HybridBatchEngine._forward`).
- The recurrent state is float32, and the conv state has the projection's dtype.
- `_gdn_ok` was set at fusion time: the norm eps is `1e-6`, the conv weight has shape `(C, KC, 1)`, and `supported(Hk, Hv, Dk, Dv, KC)` is true. That function requires `Dk == Dv == 128`, `Hv % Hk == 0` and `KC >= 2` (`fuse.fuse_model`, `gdn_kernel.supported`).

When `want_states` is on and S > 1, the layer stores `cache.token_states` and `cache.token_conv`. `engine.rewind` uses them to roll back rejected draft tokens (`fuse.FusedGatedDeltaNet._mix`, `engine.rewind`). The `set_want_states` helper is defined at `engine.py`. Otherwise the stock recurrence (`gated_delta_update`) runs. Its q/k norm uses eps `1e-6 / Dk` so that it matches the reference l2norm, as mlx-lm 0.32 and later do (`fuse.FusedGatedDeltaNet._mix`).

**Prompts and MLX's op.** An unpadded prompt (no mask, no `cache.lengths`, more than 4 tokens) can go through MLX's own `mx.fast.gated_delta_update` instead, a chunked algorithm of matrix products with a version for the M5's neural accelerators. `kernels.gdn_fast` decides per layer shape and dtype, from timings `locals tune` makes with the whole model reading 512- and 2,048-token prompts each way (`gdn_model_tune`, keys `GDN{Hk}x{Hv}x{Dk}x{Dv}xT{512|2048}`); the op is kept where it is at least 3% faster. Timed alone, the op is 1.3-1.9x faster on an M2 Pro, but inside Qwen3.5-4B it was not (909 against 898 ms for 512 tokens, 3,389 against 3,366 ms for 2,048), so it is timed whole. Untimed shapes keep mlx-lm's kernel. With a mask the op is 12-50x slower and is never used. `LOCALS_GDN_FAST=1` or `0` forces it; `locals tune --report` shows the timings.

## Flint: a mixture of experts (`models/flint.py`, `moe.py`, `qk_kernel.py`)

Recursive's Flint is a 40B mixture of experts with 2.5B parameters active per token: 49 layers, the first two with a
dense SwiGLU MLP, the other 47 with 256 routed experts (6 per token, by sigmoid scores renormalized to sum to 1) and a
shared expert; grouped-query attention (32 query heads, 4 key/value heads of 128) with q/k RMS norms and a learned sink
per head, RoPE only on the sliding-window layers (3 of 4, a window of 513). mlx-lm has it only in an unreleased pull
request (ml-explore/mlx-lm#1998), so `models/flint.py` carries the same computation in MLX operations, and
`models.register()` puts it at `mlx_lm.models.flint` before `Runtime.load`, `locals.lm.load` and the stock engine load
a model. Where the installed mlx-lm has its own, that one stays: `mlx/<model>` is then still stock mlx-lm. With MLX
0.32.4 the module's logits equal the pull request's bit for bit.

`fuse_model` recognizes both modules' classes (by class and module name) and makes, in each layer:

| Target | Result |
|---|---|
| Attention q/k/v | `qkv_proj`, `FusedFlintAttention`; q/k norms and RoPE through `qk_kernel.qk_norm_rope` (16-bit activations, heads a multiple of 128), which also writes v as its own array; `_mix` (between the projections) for `mixed.py` |
| `SparseMoeBlock` | `FusedFlintMoe`: router logits from `moe.router`, the choice from `moe.route_topk`; few tokens through `moe.experts_up` / `moe.experts_down`, more through `FusedSwitchGLU` |
| `switch_mlp` gate/up | One `QuantizedSwitchLinear` of twice the rows (`moe.fuse_switch_glu`): quantization groups run along the input, so it is exact |
| Shared expert | gate/up fused as any SwiGLU MLP (`FusedMLP`) |

**Why.** On an M4 Pro a one-token Flint step is about 600 dependent kernel launches deep, and each costs about 5 us
before it reads anything, whatever its size (a residual add: 5.5 us, an RMS norm: 6.6 us). The 1.3 GB a token reads
take 5.9 ms at the 218 GB/s this M4 Pro reads at best (a kernel summing a 256 MB buffer; MLX's qmv reaches 202 on a
large 4-bit matrix, 125 to 155 on Flint's 5 MB attention projections); stock mlx-lm's step took 11.7 ms. The kernels here remove launches on that chain:

- **Router** (`router_logits`): one simdgroup per expert in 64 small threadgroups, the bf16 weight read as it is and
  every dot product summed in float32 (as `x.astype(f32) @ W.astype(f32).T`, within 1.5e-7). MLX's float32
  matrix-vector product took 42 us a layer, after casting the 1 MB weight to float32 each step: 2.0 ms of the step,
  now 0.6. Up to `ROUTER_MAX_ROWS` (16) rows; a prompt takes the stock path.
- **Choice** (`route_topk`): sigmoid, top-k by k rounds of a simdgroup argmax (ties to the lower index), and the
  renormalization, in one kernel instead of five. The same experts as the reference on every row tested.
- **Experts** (`experts_up`, `experts_down`): gather, slices, swiglu, gather, weighted sum, cast and the shared
  expert's add were eight dependent kernels, 70 us a layer at one token. `experts_up` writes swiglu(gate, up) for every
  (token, expert) pair; `experts_down` sums the down projections with the routing weights and adds the shared expert's
  output. A lane takes a group of 64 weights; a value is masked in place against inputs pre-divided by its power of
  two, as MLX's qmv does (shifting each value made the first version compute-bound: 74 us against MLX's 42). On an M4
  Pro at one token: 43.7 and 35.6 us against 42 + 5 (swiglu) and 45 for the stock kernels. They round where the stock
  graph does, so values differ by a last bit where a sum runs in another order. Up to `EXPERT_MAX_ROWS` (16) tokens;
  more take `FusedSwitchGLU`, whose sorted gather reads each expert once for all its tokens.
- **q/k** (`qk_norm_rope`): both norms and both rotations in one kernel instead of four. It saved only 0.1 ms: the q
  and k branches did not wait on each other, and MLX's encoder overlaps them. The norms equal `mx.fast.rms_norm`
  exactly (the normalized value is rounded before the weight's product); the rotation equals `mx.fast.rope` in 99% of
  values and is a last bit off in the rest.

**Command buffers.** MLX ends a command buffer once the inputs encoded into it pass `MLX_MAX_MB_PER_BUFFER` (50 MB on
an M4 Pro), counting each input at its whole size. The expert kernels were handed a layer's whole expert tensors (350
MB, of which a token reads 8), so each of them ended a command buffer: about 94 a step, and the GPU waited between them
(the main thread spent 28% of a step waiting for it, 13% after). `moe._experts_buffers` hands them a view of the first
expert of each (the same buffer, which the kernels index past it): 8.75 ms a step instead of 10.2, the same tokens,
114.6 tokens/s for one request instead of 102 and 264 instead of 255 at eight. Raising the limit itself does as well
for one request, but a command buffer then keeps more of a prompt's temporaries alive: reading 8 x 256 tokens, or a
32k prompt, ran out of GPU memory on 24 GB.

**Memory.** Two things held memory that stock mlx-lm does not: the projections fused away stayed in MLX's buffer cache
(2.5 GB of Flint's; for Flint, `fuse_model` now ends with `mx.clear_cache()`), and v, a view of the fused projection, kept the
whole projection of each sliding-window layer alive in the ring that keeps a prompt's first chunk as it is handed it
(0.7 GB for a 2k chunk; `qk_norm_rope` writes v as its own array). After a 2,048-token chunk the patched model holds
what stock mlx-lm holds, 18.04 GB.

**Mixed passes** (`mixed.py`): decode rows and a prompt chunk in one pass work for Flint as for Qwen3.5. Through the
server, three replies streaming while an 8,000-token prompt arrived stalled for at most 2.8 s, against 9.7 s (the whole
prompt) with `LOCALS_MIX_CHUNK=0`; the prompt's first token came after 10.4 s against 9.8, the three wrote 104 tokens/s
together against 107.

**A batch's experts read once** (`moe.expert_order`). The expert kernels took a simdgroup per (token, expert) pair,
so rows that chose the same expert (16% of a batch's choices at 8 rows of Flint's routing, 27% at 16) each read it.
They now take the pairs in the order of their experts (one argsort a layer, none for one token): the simdgroup at the
start of each run of one expert loads its weight words once and serves the run, the others return; the down
projection writes each pair's output and a combine sums a token's pairs in their order, so the outputs are bit for
bit the same. Alone, at Flint's shapes, up and down take 334 us a layer at 8 rows instead of 367 and 620 at 16
instead of 700; even at one row 2% less (the down projection's pairs run side by side). Decoding: 284 tokens/s at 8
rows instead of 265, 313 at 16 instead of 288, 117 at one instead of 115; through the server, every reply streaming,
276 at 8 clients instead of 256 and 305 at 16 instead of 281. MLX's sorted gather (each expert once) was slower at
8 and 16 rows than either: 233 and 277.

**Several rows: the arithmetic, and fewer kernels a layer.** In the paper's terms (Breaking the Space Barrier,
section 3) a step costs a weight stream, one read of the weights it needs; for a mixture of experts that is the dense
weights plus the union of the experts the batch chose: at 8 rows of Flint's routing 40 of 256 a layer, 2.6 GB a step,
12 ms at 218 GB/s, against 0.4 GB at one row. The paper notes that its GPU's step is bound by arithmetic from four
rows, and Flint's expert kernels are: at 8 rows
they took 15.7 ms a step, with the loads alone (the dot products made trivial) 11.8 and the arithmetic alone (no
weight loads) 13.7. Two changes cut the arithmetic, each row's sums in the same order (the same bits):

- From `EXPERT_ROWS_FROM` (4) tokens a simdgroup of `experts_up` takes 2 hidden units, so each chunk of the input is
  converted and prescaled once for 4 weight rows, and a lane of `experts_down` 4 output rows (3 or 4 units, or 8
  rows, spill registers: 18.7 ms).
- A 3-bit value becomes a float without an int-to-float conversion (`qdot8`): masked in place, ORed into the mantissa
  of 2^23 and 2^23 subtracted, exact below 2^23; the value in bits 21 to 23 is shifted down 3 and its input divided by
  2^18 instead of 2^21, the same product.

The experts then take 14.2 ms a step at 8 rows, 8.1 instead of 8.6 at 4, 26.2 instead of 29.3 at 16, the same at
one. Then the kernels between them, each a launch and a wait on the one before (about 2 us a dependent kernel at 8
rows), all with the same bits:

- `route_topk(order=True)` also orders the slots by expert: one threadgroup holds every token (up to
  `ORDER_MAX_ROWS`, 16), and its threads rank the slots, so no sort kernel a layer.
- The MoE layer's residual add is the combine's last step (`experts_down(residual=...)`, `FusedFlintLayer`).
- The attention's residual add and the post-attention norm are one kernel (`norm_kernel.add_rms`), laid out as MLX's
  own RMS norm (4 values a thread, a simdgroup sum, the partial sums summed by one simdgroup, a precise rsqrt):
  the bits of `x + r` and `mx.fast.rms_norm`, checked on 42M values.
- Each layer's input norm is computed by the kernel that ends the layer before it (`FusedFlintBody`): the combine,
  laid out the same way, writes the layer's output and the next layer's norm of it; after the two dense layers,
  `add_rms`.

An 8-row step went from 926 kernels to 733. Decoding in the process (the package's source as 256-token prompts, 48
steps): 305 tokens/s at 8 rows instead of 284, 225 at 4 instead of 211, 179 at 2 instead of 170, 340 at 16 instead
of 314, 117 at one as before; the same tokens and logits at 1 to 16 rows over 41 steps. The batch engine alone
writes 300 at 8 rows (224 at 4). Through the server, with the clients on the same Mac and every reply streaming, 289
to 293 at 8 clients (276 before), 216 at 4 (204), 320 to 324 at 16 (305): a busy CPU slows the GPU here (the engine
alone at 8 rows: 293 with four processes parsing JSON beside it, 299 without), and the server's steps are 1% longer
than the engine's alone, not more.

**Few-row matmuls: the weights as 1 + q/16** (`qmv_frag.launch_q`, the `fragq` family, for Flint's layers). At 8 rows the dense matmuls
(the attention's projections, the shared expert, the output layer) took 8.5 ms of a 26.4 ms step, twice what their
weights take to read. Each weight serves one 8 x 8 matrix product there, and `qmv_frag` spends half again the
product's own arithmetic dequantizing its two weights a lane (shift, mask, int-to-float, the scale's fma, twice): this
GPU's matrix units run at its scalar rate (2.85 T multiply-adds/s), from the same ALUs. All of Metal's mixed products
run at that rate (bf16 x bf16 into float among them), so `fragq` feeds the matrix units a nibble as it is: in the top
of a bf16 (or fp16) mantissa it is 1 + q/16, exact, and two of them 16 bits apart in one word take one shift, one
mask and one or; a k-order in which each lane's two weights are such a pair (no copy of the weights in another
layout: there is no room for one); the activations as they are; and a group's scale and bias on a float accumulator,
as MLX's qmv factors them. A quarter of the product's arithmetic instead of a half. Timed as the model runs them, each
call waiting on the one before, at 8 rows: q/k/v 44.4 us against `qmv_frag`'s 51.1, the attention's output 41.1
against 45.5, the shared expert's down projection 13.0 against 14.3, the output layer 968 against 1,124. Timed the
tuner's old way, back to back, the kernel was 5 to 15% faster on every shape and the model 2% slower at 8 rows (it
chose 4 tiles a simdgroup, which overlap well and wait badly), so the tuner now times chains (below,
"Autotuning"). With its choices, decoding at 8 rows went from 302 to 317 tokens/s, at 16 from 339 to 352, at 4 from
224 to 227 (three interleaved rounds each); one row is MLX's kernel as before. Through the server, 8 clients 305
tokens/s instead of 289 to 293, 4 clients 221, 16 clients 338.

**Prompts in bands** (`FusedFlintAttention._banded`). A 2,048-token chunk in a sliding-window layer was one attention
of 2,048 queries against the ring's 512 keys and the chunk's 2,048 under a mask, four in five of the scores masked.
In bands of `FLINT_BAND` (512) queries against the keys their window reaches (slices of the keys and of the mask), the
scores are the same (equal logits) and a prompt is read 11% faster from 4k tokens: 844 tokens/s instead of 760 at 4k,
694 instead of 627 at 16k, 560 instead of 504 at 32k (the body, in 2,048-token chunks). `LOCALS_FLINT_BAND=0` turns it
off.

**Prompt chunks.** The engine reads a prompt in 1,024-token chunks, halved as the context grows (`PREFILL_SCORES`: 512
past 15k, 256 past 31k) so that a chunk's attention scores stay small. Flint's prompt attention holds none (MLX's fused
causal attention in the full layers, the bands in the window layers), and 2,048-token chunks read 5% faster than
1,024 (851 against 799 tokens/s at 4k, 560 against 535 at 32k, 0.3 GB more at the peak). `fuse_model` sets the
model's `prefill_chunk_tokens` (2,048) and `prefill_scores` (2^26), which the engine takes over its defaults: 2,048
tokens to about 30k, 1,024 to about 63k. Through the server the first token of a 30k-token prompt came after 54.3 s
instead of 58.1; a 35k prompt, the most a 24 GB Mac's server takes, read without error, and a 60k one with
`LOCALS_KV_BITS=8` in 159 s instead of 177.

**The batch caches' mask.** The engine decodes even one request through mlx-lm's batch caches, whose mask for one
query a row only marks left padding. With no row padded it is all true, and it costs MLX's attention 40% (510 us
against 358 a layer at 30k keys): one request wrote 61.7 tokens/s at 30k through batch caches, 72.4 through its own.
`fuse._unpadded` reads the padding on the host (already evaluated, but for the step after rows join or leave) and the
full-attention layers then attend without the mask: 72.1. A padded batch keeps it. The window layers' masks (513
keys) cost about 1%, and stay.

**Passes of 5 to 8 tokens** (`fuse.attend_few`). MLX's attention runs a one-query kernel up to 4 queries and its matrix
kernel from 9; from 5 to 8 it takes a path twice as slow as 9: a full-attention layer at 1,024 keys took 306 us for 8
queries against 159 for 9, at 8,192 keys 2.1 ms against 1.2, a window layer 173 against 96 us. Forced spans of a
typed tool call (5 or 6 tokens) hit it in all 49 layers. Such a pass is padded in front to 9 queries: MLX's
causal mask aligns the last query with the last key, so the real queries keep their keys; an array mask gets copies
of its first row in front; the padding's outputs are dropped. A pass of 8 tokens after 1,024 takes 38.6 ms instead of
47.2.

**Long contexts.** One growing prompt (the package's own source), read 2,048 tokens at a time, one request writing:

| Context | Reading, mlx-lm / Locals | Writing, mlx-lm / Locals | Peak GPU memory, mlx-lm / Locals |
|---|---|---|---|
| 2,048 | 642 / 647 tok/s | 79 / 90 tok/s | 19.54 / 19.86 GB |
| 8,192 | 545 / 551 | 74 / 84 | 20.29 / 20.45 |
| 16,384 | 456 / 459 | 67 / 74 | 20.51 / 20.71 |
| 24,576 | 383 / 390 | 63 / 71 | 20.77 / 20.90 |
| 32,768 | 329 / 336 | 59 / 59 | 21.02 / 21.12 |

Reading a prompt is as fast as mlx-lm's (these kernels are for few rows). At 32,768 tokens both pass the 20 GB the GPU
was given and the gain is gone; the server lets a 24 GB Mac's Flint take about 35,000 tokens. Through the server, the
first token of a 13,094-token prompt came after 20.7 s and the reply went on at 74 tokens/s.

**8-bit keys and values** (`qkv.py`, `LOCALS_KV_BITS=8`). Flint's 14 full-attention layers keep 28 KB a token in
bf16, so a 24 GB Mac holds about 35,800 tokens next to the model; its config asks for 8-bit keys and values
(`kv_key_bits`, `kv_value_bits`, which mlx-lm's loader drops). With the switch on, those layers keep MLX's affine 8-bit
groups of 64 (15 KB a token; the sliding-window layers stay bf16, 513 tokens each) and the server takes requests up
to 67,584 tokens: a codename hidden in 37,844 and in 59,778 tokens of source was found (87 and 177 s). mlx-lm's own
quantized cache attends with three kernels and no attention sinks, which Flint has on every head, so `qkv.attend`
is a kernel of its own: Flint's 8 query heads a key/value head are an 8 x 128 matrix, so 8 keys at a time give an
8 x 8 tile of scores on the GPU's matrix units with no sums across lanes; each lane unpacks its own two elements of
each fragment straight from the 8-bit words (no threadgroup memory), with the head dimensions permuted so that a lane
reads whole words; a head's softmax row lives in four lanes; a second kernel joins the blocks with the sink. A
prompt unpacks what it reads and goes through MLX's attention. `BatchQuantizedKVCache` is mlx-lm's BatchKVCache with
every buffer a (words, scales, biases) triple, and the batch engine counts its bytes a token.

One 32,768-key layer (14 of them chained), against MLX's bf16 attention at 389 us: a simdgroup a head, summing
across lanes each key, 1,240 us; the 8 heads in one simdgroup, 950; on the matrix units through threadgroup memory,
1,310 (one threadgroup a core); fragments filled in place, 889; dims permuted for whole words, 498; the join in
parallel, 479. At 8,192 keys: 173 against 120. Each new token's keys and values are quantized and stored at every
step (two quantize kernels and six writes a layer), which is most of what the switch costs at short contexts:

| Context | Writing, 8-bit / bf16 | Keys and values, 8-bit / bf16 |
|---|---|---|
| 1,024 | 83.8 / 96.5 tokens/s | 0.06 / 0.07 GB |
| 8,192 | 75.8 / 84.8 | 0.17 / 0.28 GB |
| 16,384 | 67.7 / 77.2 | 0.29 / 0.51 GB |
| 32,768 | 59.2 / 61.4 | 0.54 / 0.98 GB |

So it is a switch for long work, off by default: twice the context for 4 to 13% of the writing speed.

**Forced spans in one pass, typed calls.** One request alone gets its forced spans in one pass (`hybrid_batch._solo`),
which the engine refused for Flint because sliding-window caches cannot be rewound. A forced span never is: its
tokens are certain, and only the pass's last position is sampled. So `_solo_ok` now takes `BatchRotatingKVCache`
and `qkv.BatchQuantizedKVCache` layers for spans, and drafts (which a rejection rewinds) stay off for them
(`_solo_drafts_ok`). Flint's tool calls then gain from `--typed-tools` (`FlintXML.typed_call`, docs/decoding): the
grammar writes parameter names, so `<arg_key>filePath</arg_key><arg_value>` after `read` is a span of five tokens.
On 12 OpenCode-like tasks the untyped grammar let Flint break 4 of 12 greedy calls and 11 of 39 sampled ones
(`path` for `filePath`, `bash` without its required `description`); the typed one none, with 10% fewer passes
(603 against 672), and 99.5 tokens/s against 98.8 when the spans go a token a step (docs/benchmarks, section 11).
A pass of several tokens reads every token's experts, so a pass over a sampled token and its span of five costs
about three one-token steps (34 ms against 10), not one.
The typed grammar fixes the schema's order, so a model that would write `path` before `pattern` writes `pattern`
first; with `--walk`, which large tool sets need, spans go a token a step.

Tried and left out:

- **Prompt-lookup drafts** (`hybrid_batch._solo`), left out: this work keeps to decoding as it is, not speculative.
  They need the window layers rewound (built and measured: a ring of the window plus 64 slots per request, a linear
  batch cache dropping its oldest slots 64 at a time, as fast as mlx-lm's rings) and drafts weighed against their
  pass, which reads every draft token's experts (16 tokens 61 ms, against 8.7 for a step): by how far back the lookup's
  match goes (14% of a draft kept at a bare 3-token match, 98% from 40 on), one request then wrote a file rewrite 1.41x
  faster and a quoted document 1.67x (1.86x sampled), prose unchanged; under Qwen3.5's own width rule an agent's
  thinking was 6% slower. A pass of several tokens rounds differently from one-token steps, so a greedy reply with
  drafts left the one without them at a near tie.
- A fused residual add + RMS norm body (`norm_kernel.add_rms`) for one row: no faster here either (8.84 against 8.70
  ms a step); a custom kernel's call costs the CPU more than MLX's two, and the step is as much the CPU's as the
  GPU's. With several rows the GPU bounds the step, and `FusedFlintBody` (above) is in: unchanged at one row.
- **The choice inside the expert kernels**, each simdgroup computing its token's top 6 from the logits (one launch a
  layer fewer): 9.23 ms against 8.80. Every simdgroup waits on the choice before its first weight load.
- **Four barrier stages instead of six** (the shared expert's kernels ordered with `mx.depends` next to the router,
  the choice and the experts' gate/up, so MLX's encoder needs fewer barriers): no change (8.75 / 8.81 against 8.68 /
  8.84 ms), nor with each layer's MoE half under `mx.compile`, which cut the CPU's graph building from 3.1 to 1.7 ms a
  step: the GPU then bounds the step at about 8.7 ms. Through the server, whose engine adds its own work on the CPU,
  one reply wrote 107.9 and 106.9 tokens/s with it against 108.1 and 107.4 without. At 8 rows, where the GPU bounds
  the step, the shared expert's kernels beside the router, the choice and the experts' gate/up (5 barrier stages a
  layer instead of 7) were slower: 294.6 tokens/s against 302.0.
- **For the expert kernels at 8 rows** (14.4 ms a step as kept): a run table from `route_topk` (at a run's first
  slot its expert and end, so a simdgroup reads one word instead of following the order and the choices), 15.9 against
  15.2 ms for the choice and the experts together, every simdgroup's weight loads then starting at once; the input
  prescaled once a layer by a kernel of its own (14.8); each row's raw weight words kept and unpacked in the loop
  (16.2); vector loads of the weights and the input (14.6); Metal's fast or relaxed math (14.6 and 14.7, other bits).
- **For `qmv_frag` at 8 rows**: the nibbles masked in place against scales prescaled for each position (within 5%
  either way), converted without int-to-float (3 to 6% slower), the next chunk's inputs loaded ahead (2 to 18% slower:
  registers); for the shared expert's shapes other tiles and split-K, within 5%. Its time is set by the matrix units
  and the dequantization they share an ALU with, which `fragq` cuts (above, "Few-row matmuls").
- **For `fragq`**: the next group's inputs, scales and biases loaded ahead (2 to 26% slower), 32-bit offsets instead
  of a pointer a tile (the same). Its threadgroup's input sums cost it 0 to 3 us in a chain.
- **A few-row kernel of Locals's own for 2 to 6 rows** (a lane one weight word of each of R rows, consecutive lanes
  consecutive words, the inputs prescaled once a word for every row): as fast as MLX's at 2 rows, slower from 4
  (registers). From 5 rows `fragq` wins, from 2 to 4 mostly MLX's own.
- `MLX_MAX_OPS_PER_BUFFER` at 100 and 400: at 4 and 8 rows slower than the default (211 and 299 against 222 and
  303 tokens/s).
- **Experts shared by rows read once**: the grid ordered so the simdgroups of one weight row for every token run side
  by side (262 against 265 tokens/s at 8 rows), and a down kernel that reads each distinct expert once for all its
  tokens (the same output; 155 against 142 us at 8 rows, 324 against 260 at 16: finding the shared experts in each
  simdgroup cost more than the reads it saved).
- **Faster 8-bit attention**: four score accumulators (448 against 477 us a layer at 32k), MLX's GQA two-pass layout
  with the scale and bias folded into the dot products (553), keys on lanes with one reduction per 32 keys (461), and
  the matrix-unit kernel on bf16 keys (520 against MLX's 394). All are bound by arithmetic, not by the bytes read.
- `MLX_MAX_OPS_PER_BUFFER` from 20 to 1,000: within noise once the expert kernels stopped ending command buffers.
- **Faster few-row matmuls** for a batch's attention projections, shared expert and output layer, which run near
  this GPU's matrix-unit rate (2.85 T multiply-adds/s, float or half alike; q/k/v at 16 rows is 168M of them, 59 us at
  best, against `qmv_frag`'s 106): `qmv_frag`'s tiles and splits swept again (within 10% of the tuner's), its half
  fragments (`launch_h`: 73 against 75 us at 8 rows, 117 against 106 at 16), the activations staged once a
  threadgroup in fragment order (no faster), two accumulators a tile (88 against 74), the input split among a
  threadgroup's simdgroups (68 to 73 against 76 to 78 at 8 rows, slower at 16). A kernel of another design,
  `fragq` (above, "Few-row matmuls"), took 5% off an 8-row step.
- The router at 8 and 16 rows split among 2 to 8 simdgroups an expert: slower (37 against 35 us at 8 rows).
- Experts' input prescaled once a threadgroup instead of in every simdgroup: the same output, slower (66.6 against
  50.9 us): the arithmetic it saved was hidden behind the loads, the barrier it added is not.
- **Faster prompt reading.** Where a 2,048-token chunk's time goes (the body, each part swapped for zeros):

  | Context before it | Chunk | Routed experts | Shared expert | Full-attention layers' attention | Window layers' attention |
  |---|---|---|---|---|---|
  | 0 | 2.41 s | 1.05 s | 0.23 | 0.08 | 0.25 |
  | 8,192 | 3.13 | 1.05 | 0.23 | 0.78 | 0.24 |
  | 16,384 | 3.88 | 1.06 | 0.23 | 1.54 | 0.26 |
  | 28,672 | 5.17 | 1.01 | 0.24 | 2.83 | 0.33 |

  The full-attention layers at 28k do 10^12 operations a layer in 202 ms, 4.9 TFLOPS, about 85% of what this GPU's
  matrix units do at most (2.85 T multiply-adds/s measured; a bf16 GEMM, 5.9 TFLOPS): no exact kernel gains much there.
  The routed experts go through MLX's sorted gather_qmm, whose tiles are 16 rows of one expert (its time steps with
  every 16 rows an expert: 8 rows cost what 16 do, 40 what 48 do; 4.8 TFLOPS in whole tiles, against 5.3 for one
  quantized GEMM of the same arithmetic): Flint's routing gives an expert 1 to 675 rows of a chunk (median 35), so
  15.7% of the rows it computes are padding, at most 0.15 s of a chunk. A grouped GEMM of Locals's own cannot take it
  back: `qmv_frag`, its best few-row kernel, at its best case (4-bit weights, cheaper to unpack than Flint's 3-bit;
  whole tiles; no gather; 256 experts' gate/up stacked into one 262,144 x 2,048 matrix) does 4.08 TFLOPS on 8-row
  tiles and 4.55 on 16-row ones, so 8-row tiles (padding down to about 7%) would give at most 3.8 and 16-row tiles
  for full experts with 8-row ones for the rest at most 4.2, against MLX's 4.0 to 4.2 with the padding; 3-bit
  unpacking, the gather and the tile schedule only take from that. An 8-row tile in MLX's own kernel for an expert's
  last rows is the change that would. Projections dequantized once a chunk for a bf16 GEMM are 6 to 7% faster alone (q/k/v 7.58 against 8.16
  ms at 2,048 rows), within noise in the model (831 tokens/s at 4k against 844); 4,096-token chunks 2.5% faster for
  0.4 GB more at the peak.

Measured on an M4 Pro (24 GB, the GPU limit raised to 20 GB), mlx-community/flint-mixed-3-4bit, 256-token prompts,
decode steps pipelined as the engines run them (all of it, and through the servers: docs/benchmarks, section 11):

| Requests at once | stock mlx-lm | Locals before | Locals |
|---|---|---|---|
| 1 | 85 tok/s | 79 | 118 |
| 4 | 177 | 174 | 212 |
| 8 | 202 | 223 | 284 |
| 16 | 245 | 279 | 313 |

**Accuracy.** Teacher-forced over 256 decode steps of real text, the patched model's choices against stock mlx-lm's
are as far apart as stock mlx-lm's against itself with the prompt read in two chunks instead of one: top-1 agreement
95.3% and mean KL 0.048, against 95.3% and 0.038 (per component 0.027 to 0.048); the loss moved by -0.02 to +0.03.
A 3-bit mixture of experts in bf16 is that sensitive to the order of a sum: a token whose sixth and seventh experts
score within rounding of each other routes differently.

## LFM3 (`models/lfm3.py`)

Liquid's LFM3-1.7B (`--model lfm3`, `LiquidAI/LFM3-1.7B-MLX-4bit`, 1.0 GB). No mlx-lm release has it yet (Liquid's
model card: support "in progress"), so `models/lfm3.py` carries the computation of Liquid's `modeling_lfm3.py` in MLX
operations, and `models.register()` puts it at `mlx_lm.models.lfm3`. It is LFM2 with a third layer type. Of its 24
layers, 13 are LFM2's gated short convolutions, 7 wide instead of 3 (an `ArraysCache` of the last 6 inputs), 5 attend
over a 256-token window (a `RotatingKVCache`) and 6 over the whole context (a `KVCache`). The attention is grouped-query
(16 query heads, 4 key/value heads, head size 128) with q/k RMS norms and a sigmoid gate on each head's output.
The window layers rotate the whole head (theta 10,000); the full layers rotate the first half of each head's
frequencies, keeping the whole head's progression (theta 1,000,000), and leave the rest unrotated: `mx.fast.rope`
with `freqs` whose tail is infinite, since its `dims` would rotate a smaller head instead. Each mixer's and each
MLP's output is normed again before the residual. Liquid's MLX builds keep the weights under `language_model.`;
`sanitize` takes that and the original checkpoint's names.

Checked against Liquid's PyTorch code (transformers 5.21, float32, a 759-token prompt past the window): every
position's top token the same, logits within 0.001, and 40 greedy tokens the same through a cache filled in two chunks.
In float16, which `set_compute_dtype` picks on an M2, the top token was the same at 99.7% of positions (bfloat16:
97.4%, like PyTorch's own bfloat16, 97.2%). Locals's engine with MLX's kernels and bfloat16 writes the same tokens as
mlx-lm. Nothing in `fuse.py` applies to it (its MLP's projections are `w1`/`w3`), and the tuned kernels take its
4-bit layers.

LFM3's `config.json` names Liquid's Python code for transformers' `AutoConfig`, which transformers 5.19 does not
have: loading the tokenizer asked in a terminal whether to run that code, and went on without it after 15 s.
`models.register()` gives transformers a plain config class for `lfm3` (`_CONFIGS`), so it neither asks nor runs it.
Its chat template is Qwen3.5's calls with two newlines between calls, and a model that thinks with thinking off, so
its requests think unless they turn it off: see [Decoding](../decoding/README.md) (`formats.call_gap`,
`formats.thinks_when_off`) and [Prompt cache](../prompt-cache/README.md) (`preserve_thinking`).

## Switched-off kernels

- **Fused add + RMS norm** (`norm_kernel.add_rms`). It computes `h = x + r` and `rms_norm(h) * w` in one kernel, which halves the norm launches of a pre-norm layer (`norm_kernel.py`), laid out as MLX's own norm for one row so that both outputs are MLX's bits. It needs a hidden size divisible by 128, at most 4,096, and uses a quarter of it in threads per row (`norm_kernel.supported`). Flint's layers use it (`moe.FusedFlintLayer`, `moe.FusedFlintBody`). `FusedHybridBody` would use it for Qwen3.5, but `USE_ADD_RMS = False`: measured at one row, it was no faster than MLX's two kernels. With the flag off, the body calls the stock `__call__` (`fuse.py`, `fuse.py`).
- **Ragged batch attention** (`attention.ragged_attention`). Adapted from MLX's `sdpa_vector`, it handles all rows of all requests in one launch. Row r sees the first `nkeys[r]` keys of KV slot `slots[r]`, and K/V are stored slot-major as `(n_slots, n_kv_heads, cap, D)` (`attention.py`). A GQA variant processes one (row, kv head) per threadgroup, so each K/V vector is read once (`attention.py`, `attention.ragged_attention`). `packed.py` calls it only when `USE_RAGGED` is set, no segment is a tree, and every segment has at most 64 tokens. The flag is False because per-request MLX SDPA keeps outputs identical to single-stream decoding (`packed.py`, `packed.packed_forward`).

## Inkling 2 Mini (`models/inkling2_loop.py`, `inkling.py`)

Thinking Machines' Inkling 2 Mini (`thinkingmachines/Inkling-2-Mini`): 26.4B parameters in 24 layers, of which
layers 6 to 17 run three times, so a token passes 48 layer visits, each with its own caches. Every layer routes a token
to 8 of 128 experts. No mlx-lm release has it; `models/inkling2_loop.py` computes what the draft ml-explore/mlx-lm#2086
computes, with MLX operations only and under the same parameter names, and `models.register()` puts it at
`mlx_lm.models.inkling2_loop`. A line-by-line comparison with transformers' `modeling_inkling2_loop.py` found the same
formulas, order, masks and weight layouts; the short convolutions and the embedding's norm are computed in float32
here, as transformers does.

**The build.** The release is 19.5 GB (its maker asks for 32 GB of memory): the experts in NVFP4 in layers 0 to 19
and in MXFP8 in layers 20 to 23, everything else bfloat16. `python -m locals.convert_inkling` makes a 15.6 GB build:
the NVFP4 experts as released, bit for bit (MLX reads the format: 4-bit floats, an 8-bit scale per 16, a scale per
expert); the MXFP8 experts in NVFP4 too, each block of 16 with the 8-bit scale that loses least (8.6% relative error
on those weights; MLX's own quantizer, which takes the nearest scale, 9.5%; 4-bit affine 9.2%); attention's six
projections, the embedding and the output layer 8-bit affine; text only. Attention at 4 bits was measured and left
out: the same next token as the 8-bit build 79% of the time over 1024 tokens (perplexity 18.5 to 24.8), for under 2 ms a
token. The output layer at 4 bits: 96.4%, 1 ms.

**Caches.** Two entries a visit, 96 in all: the visit's keys and values (a `RotatingKVCache` of 1024 in the 20
sliding layers, a `KVCache` in layers 5, 11, 17 and 23) and an `ArraysCache` of the last three inputs of its four short
convolutions. Flat, every entry is of a kind the batch engine merges, pads and trims (the draft pairs them in a
`CacheList`, which it does not).

**A step in kernels.** Around each visit's weight reads the model does a great many small things to vectors of
2304: norms, attention over depth, the loop's gates, four short convolutions, clips, a bias by distance, a softcapped
SwiGLU. As MLX operations that is about 125 a visit, 6000 a token: 34 ms of the reference's 55 ms step on an M4 Pro,
where the weight reads take 21 (experts 9.4 ms, attention 9, the output layer 2: all at the memory's speed with MLX's
own kernels). `inkling.py` makes each stretch between two weight reads one kernel:

| kernel | what it does |
|---|---|
| `mix` | a norm, attention over depth, the loop's gate, the layer norm; after attention also the convolution of its output and the residual |
| `kv_prep` | the clipped queries, the bias of every distance, the sink logits, the new key and value (convolutions, clip, norm) |
| `attend` | the one query over a window written round and round, with bias, sink and output gate |
| `route` | the router's scores and its 8 experts |
| `act` | the softcapped SwiGLU on interleaved gate and up rows |
| `combine` | the experts' weighted sum, its convolution, the residual |

In float32 a step in kernels is the reference's to 1e-5, and either continues the other's cache. A prompt, a batch's
rows while they are still padded, and a global layer's attention past 1024 tokens run the reference (MLX's attention
kernel for a one-token step, and for one text's pass of up to 16 tokens: `attend_past`, below).

Two things cost most of the time writing these, and are worth knowing for the next model. A GPU thread takes 25 to
45 ns an iteration of a loop, and a step is one chain of kernels, each waiting for the one before: a kernel timed as
48 independent calls looked like 17 µs and cost 560 in a step (the loop's gate, 3500 iterations a thread and 128 sums
across the threadgroup; now 87, a gate a threadgroup and a rank a thread). Time kernels in a chain. And a kernel with
a sum across its threadgroup costs about 30 µs however little it computes (the threadgroup's size and the number of
barriers made no difference), so the step's floor is its number of kernels.

**Speed** (M4 Pro, 24 GB, the 15.6 GB build, one request unless said): the reference path 18.5 tokens/s; with the
kernels 34 (29.5 ms a token); on the server, each request writing 320 tokens, 35 tokens/s for one, 54 for two, 73
for four and 81 for eight with MLX's expert kernel, and 79 for four and 95 for eight with each expert read once for
the rows that share it (`inkling_experts.py`, below). With MLX's kernel rows add less than on a dense model: each
reads its own experts, 8 ms a row and step,
while attention's projections (4.5 ms for one row, 9.7 for eight) and the output layer are read once. `attend`
takes the three query heads of a key/value head in one threadgroup (the keys and values read once: 26.8 to 11.3 ms
at eight rows). A pass that reads a prompt and steps the rows together (`mixed.py`) would save little here, since
nine tenths of a chunk is experts, which no row shares. The step's floor on this Mac is its weights: 3.6 GB a token
(48 visits of 8 experts, attention's projections, the output layer), 21 ms at the memory's speed.

**Prompts** are read by the reference path in chunks of 512 tokens (`inkling.PREFILL_CHUNK`), 300 to 320 tokens/s
to the first token (a 6,997-token prompt in 23.3 s; 28.1 s before the three changes below). A chunk is experts first:
it reads every expert of a layer once, 180 ms of a chunk whatever its length, and then 1.4 ms a token (MLX's tiled
expert kernel, 2.1 of the GPU's 2.85 T multiply-adds a second), so longer chunks read faster: 246 tokens/s in chunks
of 128, 294 at 256, 322 at 512, 338 at 1,024. Three things let chunks be longer than 256:

- Attention's weights come from one kernel (`inkling.soft`): the bias by distance, the mask and the softmax with its
  sink in one pass over the scores. As MLX operations they are six arrays of the scores' size (a `take_along_axis`,
  two `where`, a concatenate, a softmax, a slice), most of the 163 ms attention took of a 256-token chunk's 960.
- A sliding layer scores a block of 256 queries against the keys that block sees (`inkling2_loop.QUERY_BLOCK`): the
  window before its first query, to its last. At once, every query was scored against the window and the whole
  chunk: 1.21 ms a token in chunks of 1,024 where chunks of 256 took 0.64.
- A pass of 128 tokens or more is evaluated a visit at a time (`inkling2_loop.EVAL_TOKENS`). Evaluated whole, the
  arrays of several visits are held at once: 1.14 GB for a chunk of 256 and 1.97 GB for 512, beside 16 GB of weights
  on a 24 GB Mac. A visit at a time, 0.50 and 0.99 GB (1.78 for 1,024, why chunks are not longer), for 1.5% of the
  chunk's time.

A chunk's attention over a long context goes a few queries at a time (`inkling2_loop.MAX_SCORES`), so the chunk does
not halve as the context grows. The step's attention kernel does not pay for chunks (a threadgroup of 1,024 threads
a query: 1,096 ms a 256-token chunk against the reference's 959), nor do the step's kernels as a whole (1,076 ms).

**One request alone** (`hybrid_batch._solo`). A pass over n consecutive tokens of one text takes about 20 + 12 n ms
where a step takes 30: every token reads its own experts, the rest is read once. The kernels take such a pass up to
32 tokens (`inkling.SEQ_MAX`; `seq`: a row's convolutions read the rows before it, a query the keys up to its own), so a span the grammar
forces goes in one pass from 2 tokens, and so does a draft of what followed the last three tokens earlier in the
conversation. A draft's end the model does not confirm is taken back (`inkling.rewind`): a window is cut (a pass
leaves it in order, with the keys it would have pushed out), a convolution goes back to the state after the last
token kept. Since a drafted token costs 0.4 of a step whether it is kept or not, a draft is as wide as its recent
acceptance pays for (`draft_token_cost`): copying code kept 75% of 263 drafted tokens (54 tokens/s over those
stretches), free writing 31%, where it now drafts little. In bfloat16 a pass gives the tokens of one-token steps (40
of 40 on a text, mean KL 0.0004, the same as the reference's own passes).

**A pass past 1,024 tokens** (`inkling.attend_past`). Past the kernel's window a global layer's attention was MLX's
attention kernel for a one-token step, with the bias by distance as its mask, and the reference's `attend` (with
`soft`) for a pass, which turns every key to float32 and transposes them, at each of a pass's eight global visits:
8.0 ms a visit at 32k keys whatever the pass holds, where a step takes 1.2. A pass of 6 tokens there spent 64 ms on
those visits, where six steps spend 58. A pass of up to 16 tokens (`PAST_MAX`) now goes through the kernel a step
uses, 4 queries a call (`PAST_QUERIES`: what MLX's one-query kernel takes; from 9 queries its matrix kernel takes
as long as the reference's pass). The mask is built over the newest R + L - 1 keys (farther ones have no bias). The kernel
takes one sink a head and a pass has one a query; a softmax is the same with a number added to every logit of a
row, so each query's row has its sink less the call's first query's taken off, and the kernel gets that one's.

| a global visit, ms (M4 Pro, MLX 0.32.5) | 2 tokens | 4 | 6 | 8 | 12 | 16 | a one-token step |
|---|---|---|---|---|---|---|---|
| 8k keys, the reference's pass → `attend_past` | 2.0 → 0.5 | 2.4 → 0.9 | 2.0 → 1.0 | 2.4 → 1.2 | 3.0 → 1.9 | 2.2 → 2.1 | 0.4 |
| 32k keys | 7.4 → 1.2 | 7.8 → 2.0 | 8.0 → 2.8 | 8.1 → 3.6 | 8.2 → 5.4 | 8.5 → 6.6 | 1.2 |
| 64k keys | 16.0 → 2.1 | 16.2 → 3.5 | 14.2 → 5.0 | 13.5 → 6.1 | 14.6 → 9.4 | 16.2 → 13.2 | 2.7 |

(The fastest of 60 runs of each, taken in turn, on random keys of the build's shapes; the Mac was not idle.) Longer
passes stay the reference's: in calls of 4 they take as long as it. In float32 `attend_past` is
the reference's attention to 1e-6. In bfloat16 it is not: the kernel takes no mask wider than its queries, so the
bias less a sink's difference is rounded again to the 8 bits of mantissa the bias already has. On random scores,
with a bias as large as the build's (up to 14) and sinks as far from a pass's first (0.9 RMS), the output is 0.9%
(RMS) from that of one-token steps, where a step is itself 1.1% from the same attention with the bias not yet
rounded. `LOCALS_INKLING_PAST=0` takes the reference's
pass.

On the build, 592 tokens of a text in 80 passes of 2 to 16 after 6k tokens of it: 580 greedy tokens are those of
one-token steps (579 with the reference's pass), and the mean KL from them is 0.0029 (0.0040); longer contexts were
not compared this way. Turns of a coding agent's session replayed at their context (thinking, then a tool call;
temperature 1.0, two replies of up to 400 tokens a turn, tokens/s after the first token, an M4 Pro with 48 GB, two
runs each way):

| tokens before | the reference's pass | `attend_past` |
|---|---|---|
| 27k | 26.3, 29.6 | 33.1, 33.9 |
| 36k | 27.3, 27.9 | 31.4, 31.0 |
| 53k | 23.7, 23.4 | 23.6, 31.9 |
| 64k | 22.1, 21.8 | 27.1, 25.1 |

25.3 to 29.6 over the four. A way's two runs wrote the same replies; the two ways' replies part where a pass rounds
otherwise, so a pair also differs in how much of it was drafted (the 53k turn's greedy reply is the same text both
ways: 29.9 and 29.4 against 23.1 and 33.7). That turn's first run with `attend_past` was slow for all three of its
replies, with the tokens of the second run; why was not found.

**Agents.** The server keeps a prompt's prefixes from 192 tokens for this model (`checkpoint_tokens`; 1,024 otherwise):
at 300 tokens/s a 1,000-token prompt is over 3 s. An agent's next request is its last prompt, the reply and a tool's
result, and the finished row's state is in the prompt cache under exactly those tokens, so only the result is read,
as long as the reply renders as it was written. Two things made it render otherwise, and every step read the step
before again:

- The template writes an earlier turn's arguments sorted by name (`dictsort`), and typed calls wrote them in the
  schema's order. They are sorted now (`formats.Inkling.typed_call`), as the model writes them when nothing fixes
  the order (`content` before `path`, `case_sensitive` before `pattern`).
- Clients send a turn back without its reasoning, and the template writes an earlier turn's reasoning. The server
  keeps a reply with calls by its first call's id and writes the turn from it (`formats.Inkling.restore`): the
  reasoning, the text to the character, the arguments in the reply's nesting. A turn whose calls, text or reasoning
  the client changed is written as the client sent it.

Requests asked at once with one prompt (`locals run` asks for each part's versions so) each read it. At admission
Inkling 2's engine now reads once to where a waiting request's prompt parts from this one's, and keeps that state in the prompt
cache for it (`hybrid_batch.serve`: the two longest such prefixes, from `min_share` = 64 tokens; the next request of
the admission looks in the cache again). A "user" checkpoint within 32 tokens of the request's cached prefix is not
copied (`_CP_GAP`): with replies rendering as written that prefix is the finished row of the turn before, and each
request put one more copy of its state (160 MB of windows) into the prompt cache for nothing. Both are Inkling 2's
only (`hybrid_batch._inkling`): every other model admits requests as before.

`locals run`'s two-file task, 4 slots and 2 versions: 4,755 prompt tokens read past the cache in 21 s became 1,100
to 1,600 in 6 to 8 s, and the task 34 to 40 s from 49 to 50 (it was 63 s before the prefixes from 192 tokens). What
is left there is writing: 28 s of 560 steps of four rows, each row's token reading its own 1.7 GB of experts. Rows
still wait while another's prompt is read (Inkling has no mixed pass, `mixed.supported`). A plain reply (no calls) a
client sends back without its reasoning is still read again from the start of the message before it.

**Does the loop matter?** With one or two passes of the looped layers instead of three the model answered 0 and 2
of 30 questions it answers 30 of 30 with three (sums and products of 2 and 3 digits, facts; no visible reasoning, the
right answer's log-probability -0.01). The loop cannot be cut for speed.

**Replies.** A reply is messages back to back: `<|message_model|><|content_thinking|>`, `<|content_text|>` and, for a
call, `<|message_model|>NAME<|content_invoke_tool_json|>{"name":..,"args":..}`, each closed by `<|end_message|>`
(`formats.Inkling`). The template has a reasoning effort and no switch: thinking off sends the least effort (the
model may still think a line). A grammar writes the markers as their tokens (`vocab.FORMAT_TOKENS`).

**Experts read once** (`inkling_experts.py`). MLX's `gather_qmm` is one matrix-vector product a (token, expert) pair
(`fp_gather_qmv` in its kernels: the pair's expert, 4.5 MB, read and unpacked for that pair alone). At 4 bits the
product is bound by arithmetic, not by memory: 8 operations a weight in MLX's kernel, 6 of them unpacking the weight,
which is why it runs at a third of a trillion multiply-adds a second on a GPU that does 2.85 (and why that looks
like the memory's speed: 170 GB/s). A first kernel of the same layout that kept one weight word for several tokens
was no faster until the tokens' inputs were held in registers and two weights were unpacked at a time (16 bits apart
in the word, as a `half2`); from 4 tokens a slot the registers run out, so a slot is an expert and at most two of
its pairs:

| experts of a pass, 48 visits | MLX | `xmm` |
|---|---|---|
| 1 token (8 experts) | 10.3 ms | 9.7 |
| 2 tokens, 12 experts | 17.6 | 13.6 |
| 4 tokens, 19 experts | 33.5 | 23.7 |
| 8 tokens, 29 experts | 59.4 | 41.5 |
| 16 tokens, 45 experts | 115 | 77 |
| 64 tokens, 100 experts | 269 | 280 |

`slots` groups the pairs by expert in one GPU thread (no read of the routing on the host), `xmm` is used up to 32
rows (`inkling.ONCE_MAX`): a step's rows, which share experts across requests too, and a pass's tokens. Its outputs
are MLX's after rounding to the activations' type (one value in 147,000 differed, by a unit in the last place). A
prompt's chunk stays MLX's: with 16 tokens an expert its tiled kernel is at 2 operations a multiply-add, which a
kernel with matrix fragments would not beat by much once its tiles are as unevenly filled as experts are.

**The draft model** (`inkling_draft.py`). The release bundles one (`mtp.safetensors`, 0.64 GB, called DSpark): three
dense layers over a block of 8 positions, the token the target reads next and 7 masks, each position attending to the
block and to a context; the block's states go through the target's own output layer, and a recurrent head adds what
the tokens drafted before a position make likely, so 7 tokens come out of one pass of about 12 ms. The context is
the target's own stream entering visits 5, 23 and 41 and at its output, for every token it has read. Here that
context lives in three caches after the model's 96 (`Model.make_cache`), which every pass of the target feeds
(`Taps.leave`, from the reference path and from the kernels), so a prompt cache, a checkpoint, a batch and a rewind
carry it like the rest: the draft model needs the whole prompt (6.2 of 7 tokens kept on a tool call that writes a file;
2.8 when it sees the reply alone). The computation is mlx-vlm's `speculative/drafters/inkling2_dspark` (adapted
there from vLLM's).

The engine uses it where it verifies lookup drafts, for a request alone (`hybrid_batch._solo_model_draft`): the
draft's tokens while the draft model gives each over 0.8 (it is right nine times in ten on a token it gives 0.9) and
while the request's grammar allows them, fed after the next token in one pass, the unconfirmed end taken back. A try
costs a quarter of a step and each token of the pass reads its own experts whether it is kept or not, so a try is
scored in steps gained, and while the last tries lose the request goes without, for 32 tokens and twice as long each
time up to 256 (`_model_draft_seen`). Lookup drafts come first: they cost nothing to make.

| after the first token, M4 Pro | no drafts, MLX's gather | the draft model | with experts read once and wide lookup drafts |
|---|---|---|---|
| a file written through a tool (620 tokens, a copy with one name changed) | 36.9 tok/s | 63.5 | 75.6 |
| a new file through a tool (600 tokens) | 37.4 | 51.4 | 59.6 |
| code in a plain reply | 37.6 | 39.1 | 40.3 |
| prose | 37.4 | 35.9 | 36.0 |
| four requests at once | 72.8 | 73.4 | 79.4 |
| eight requests at once | 79.5 | | 94.6 |

(A row "a plain reply that copies from its prompt", 48.8, 40 and 56.4, stood in this table. Its request asked for a
tool it was not given: the reply was a call of no tool, then one argument over and over, and the drafts were of that
loop.)

With the draft model and without, a request alone at three lengths of conversation (a file read in an earlier turn,
then one question; tokens/s after the first token; each reply looked at, since with and without the draft model a
reply parts where a pass rounds otherwise, and a pair that became different texts is left out):

| after the first token, M4 Pro | 0.9k tokens before | 3k | 7k |
|---|---|---|---|
| thinking about the code (300 tokens) | 37.5 → 55.8 | 34.4 → 45.6 | 37.3 → 64.8 |
| the function written out again (900 tokens) | 50.9 → 62.2 | 54.2 → 59.6 | 55.6 → 58.0 |
| an edit through a tool (180 tokens) | 39.1 → 65.5 | | 36.2 → 61.5 |
| a file written through a tool (900 tokens) | 44.0 → 59.9 | 42.0 → 69.9 | |
| a short call (120 tokens) | 40.5 → 51.1 | | 38.6 → 44.8 |

Timed in the engine's loop (46 passes of 6.7 tokens with the draft model on), a pass's body is 78 ms, its output
layer 9 and the draft model's draft 12: about 38 + 7.3 n ms a pass, where the rules above count 25 + 6 n and 7 ms a
draft. Set by the timed numbers (and the source chosen by time a token) the rules measured worse in the one run made,
on a Mac that was short of memory during it, so they are as they were; that is open.

**Long conversations on a 24 GB Mac.** A conversation's state is 0.25 GB at 1k tokens and 0.48 GB at 7k (40 windows
of 1,024 keys, the eight full layers' keys, the draft model's), and the engine has 4 GB beside the weights. Three
things made its memory guard empty the prompt cache at every admission of a 7k-token conversation, so that every
other request read 6.4k tokens again (21 s): prompts read up to a checkpoint went in chunks of 2,048 tokens whatever
the model's own chunk (2.9 GB a pass against 1.0 at 512); a read was recorded under its chunk's size, not under the
tokens it read; and room was kept for the largest read seen, for a request with 40 tokens left to read too. Reads go
in the model's chunk now, are recorded under what they read, and a model whose passes hold memory by their size
(`read_room_by_size`) gets the room of the nearest recorded size for the tokens the cache does not have
(`hybrid_batch._read_bytes`). The cache then fills to its 2.4 GB, which left 6% of the Mac's memory free and 3 GB in
swap, so where the weights leave the engine under 5 GB Inkling asks for 1.25 GB (`prompt_cache_bytes`; `--cache-gb`
sets another): 12% free, the prefix a request went on from and its last reply kept, and the conversation's third
request answers after 0.6 s.

What does not fit in that cache is on the SSD (Inkling 2 only): the engine's disk cache, which kept system prompts
alone, also takes a conversation's state at the start of its last message, every 2,048 tokens read past the last
one saved (`disk_checkpoint_tokens`; `DiskPromptCache.save(kind="user")`), and gives it back as a conversation's
checkpoint when a request starts with it and the memory holds less. After a restart a 7k-token conversation answers
after 0.5 to 0.8 s where reading it took 22; the save is 0.2 s of that first reading and 0.48 GB of the disk cache's
4 GB. This is oMLX's cold tier (github.com/jundot/omlx: cache blocks moved to the SSD when its memory tier fills, and
restored instead of computed again) on the checkpoints Locals already makes. A 32k-token conversation's state is 1.4
GB, more than the prompt cache holds, so the engine takes such a snapshot as the request's own cache
(`DiskPromptCache.load`). Reading itself is where it was: a token is 3.1 G multiply-adds of experts alone, 1.1 ms at
the GPU's rate where a chunk now takes 1.4 and the 180 ms it spends reading every expert once, and the eight full
layers score each query against every key before it, which is what the longer conversation pays.

| a conversation of, M4 Pro with 24 GB | first reading | a later request, before | a later request, now | memory free |
|---|---|---|---|---|
| 7k tokens | 22 s (300 tokens/s) | 21 s every other request; 22 s after a restart | 0.5 to 0.8 s | 12% |
| 32k tokens | 142 s (226 tokens/s) | 142 to 154 s, every request | 1.0 to 1.2 s | 12 to 14% |
| 96k tokens | refused: 64,512 tokens fit beside the weights on a 24 GB Mac (`context_length_exceeded`, at once) | | | |

With the full layers' keys and values in 8 bits (the default since; `LOCALS_KV_BITS=16` for bfloat16) a
conversation's state is a third smaller (0.84 GB after 27k tokens where it was 1.26: the full layers' 17 KB a token
where they were 33, the windows as they were), 110,592 tokens fit where 64,512 did, and the prompt is read a little
faster (270 tokens/s after 27k where it was 244). A step attends to the 8-bit groups in place (`qkv.attend`, Flint's
kernel with Inkling's bias by distance and its sink a row); a pass over several tokens unpacks them. The next token
is the same as with bfloat16 at 48 of 48 places after 6k and after 27k tokens (mean KL 0.0018 and 0.0012). A
47k-token conversation was read in 298 s (157 tokens/s: the full layers score every key) and answered at 22
tokens/s, with 6 to 13% of the Mac's memory free; nothing longer was run. The table above is from before, in
bfloat16. On Inkling 2 Mini Base in December, after 8,000 tokens: the state 0.37 GB where it was 0.49, the same top
token at 48 of 48 places (mean KL 0.003, 0.04 at most), the greedy text the same for 48 tokens. A state saved with
8-bit keys comes back from mlx-lm with its triples as lists; `QuantizedKVCache8.from_state` makes them tuples again
(nothing took a list for 8-bit keys, and the first request from a prefix on the SSD failed).

What a long text's read holds besides its state is the pass over a chunk, and that grew with the context too. A
full layer scores a chunk's queries a block at a time (`MAX_SCORES` pairs, 0.2 GB of scores), but the blocks were
one lazy evaluation, so every block's scores lived to its end: chunk times context of them whatever the block. A
512-token chunk held 0.8 GB after 2,000 tokens, 1.25 after 10,000, and would have held 2.4 after 30,000, on top of
a state reserved whole when the read begins: three 30,000-token reads on a 24 GB Mac were stopped at 7% of its
memory free. `Attention._attend` now evaluates each block before it makes the next: 0.8 GB at any length, bit for
bit the same output, 2.6% slower at 12,000 tokens (264 tokens/s against 271). With both, Inkling 2 Mini Base read
29,890 tokens through the server in 120 s (249 tokens/s, `--cache-gb 0.25`), wrote its reply at 23 tokens/s, and
after a restart answered the same prompt after 7.0 s from the SSD's copy at 28,672 tokens; the Mac's free memory
was 11% at its lowest in the read and 9% in the reload.

Between 32k and that limit nothing was run: a 60k-token conversation's state is 2.5 GB and its reading takes
another, which would leave a 24 GB Mac a few percent of its memory.

Prose loses 4%: its tries seldom pay, and every step also feeds the draft caches. `LOCALS_INKLING_DRAFT=0` runs
without the draft model; `LOCALS_INKLING_DRAFT_P` sets the probability. MLX's expert kernel reads an expert once per
token routed to it, though consecutive tokens share experts (4 tokens use 19 of 32, 8 use 29 of 64): reading each
once for the tokens that share it (`inkling_experts.py`, above) took a pass of n tokens from 20 + 12 n ms to about
25 + 6 n, which is what makes the wide drafts in the first table pay.

**Direction adapters** (`convert_inkling --adapter FILE.gguf --base BUILD --out DIR`). Some adapters for this model
are a rank-1 LoRA at every place a layer writes (attention's output weights, each expert's output weights, the
embedding) whose B is one unit direction d a layer and whose A is minus d times the weights, so that W + BA = (1 -
dd')W: the layer's output without its part along d. AtomicChat's Inkling-2-Mini-Uncensored-LoRA (44 MB, 49 sites) is
one, made from the bfloat16 weights; against this build's 8-bit attention weights its A is -d'W to a cosine of
0.99997. Nothing of it is added to weights it was not made from: the converter writes attention's output weights
and the embedding again without their direction (8-bit as they were, in the build's own types; 1% of the direction
is left, the rounding), and the experts, 4-bit as released, are not touched: each layer keeps its direction
(`mlp.ablate`) and the experts' sum is cleared of it where it is made, in `combine`'s variant for such builds (a
threadgroup a token, since the part along d is a sum over all 2,304 dimensions; as six MLX operations a visit it
cost 2 ms a step, as a kernel of its own 1.5). The new build links the base's weight files and adds 0.7 GB; through
the server it runs within a few percent of the base (a file written through a tool 70.9 against 73.7 tokens/s,
prose 34.7 against 35.1). The model is another model: what the adapter does to its answers was not measured here.

**Inkling 2 Mini Base** (`--model inkling-base`; `thinkingmachines/Inkling-2-Mini-Base`). The checkpoint before
post-training: its release has Inkling 2 Mini's 1,244 tensors under the same names, shapes, types and offsets with
other values (byte for byte the same are only the vision tower without its two projections, the routers' biases
and the experts' scale constants: 0.58 of 19.5 GB), the same tokenizer, no `mtp.safetensors`, no chat template, and `<|endoftext|>` as its end token where Inkling 2 Mini has
`<|content_model_end_sampling|>`. Model code, kernels and engine are Inkling 2 Mini's unchanged, without the draft
model (lookup drafts still run). What is its own:

- *The build*, made on first use (`defaults.inkling_base_build`, `app.make_inkling_base`) by `convert_inkling --repo
  thinkingmachines/Inkling-2-Mini-Base`: 15.6 GB, as Inkling 2 Mini's without the draft model. The converter refuses
  to start where the disk has no room for the download and the build (`convert_inkling.room`).
- *A linked build* (`--link`, either model). Of a build's 15.6 GB, 11.5 are the NVFP4 experts of layers 0 to 19,
  copied from the release bit for bit. `--link` does not copy them: the build is its own 4.1 GB (the 8-bit attention,
  embedding and output layer, the four layers of experts converted from MXFP8, the rest) and a link to the release's
  weight file, `model-release.safetensors`. mlx-lm loads every `model*.safetensors` lazily, so the model is handed
  the build's tensors and the release's 1,244; `Model.sanitize` takes of the release's only the experts the build
  has none of, and no other tensor of that file is ever read. The loaded weights are a whole build's (15,552 MB on
  the GPU, as counted from the tensors), `defaults.weights_gb` counts what the build uses of the linked file
  (`release_weights` in its config), and a linked build whose release is gone is made again.
- *Text, not messages.* `/v1/completions` and Ollama's raw `/api/generate` take a prompt as its tokens, with nothing
  put in front: after `<|endoftext|>` the model starts a new document (`#`, a newline, "How") and gives
  `<|begin_of_text|>` under 0.0001, and 480 tokens of text cost 2.019 nats a token alone, 2.065 after
  `<|begin_of_text|>` and 2.013 after `<|endoftext|>`. A chat request is refused (`Server._continues_text`: an
  `inkling2_loop` model whose tokenizer has no chat template), with a message that says why and where text goes.
- *A raw prompt's prefixes* (`Server._text_checkpoints`, for Inkling 2's text requests; the model's
  `text_checkpoint_tokens`). A conversation keeps its state between messages; a text had none kept, and this model's
  state cannot be cut back to a shorter prefix, so the same few-shot prompt, or a document asked again with another
  ending, was read from its first token every time. A text request from 192 tokens now carries two
  checkpoints, as a chat request carries its own: its end (the engine's "shared" kind: kept in the prompt cache, so
  the same prompt again, or a longer one, reads nothing of it) and the last multiple of 2,048 tokens before the end
  (a "user" checkpoint: on the SSD too, where a state that is larger than the prompt cache has to be). A later
  prompt is read from the longest of them it starts with. A state larger than the whole prompt cache is not copied
  into it at all (`hybrid_batch._outgrows`, Inkling 2 only: mlx-lm's cache would drop every entry to make room,
  the new one last); the SSD's copy is what serves it.

| the prompt, M4 Pro with 24 GB | read with nothing kept | the same prompt again | the same start, another ending |
|---|---|---|---|
| 2,446 tokens | 7.8 to 8.2 s (300 to 315 tokens/s) | 0.08 s (before: 7.8 s) | 0.15 s (before: 7.8 s) |
| 7,561 tokens | 25.5 s (296 tokens/s) | 5.3 s, from the multiple at 6,144 | 5.3 s |

  (Run with `LOCALS_MEMORY_MARGIN_GB=3.25`, a stricter memory guard, which at 7,561 tokens left the end's copy no
  room in the prompt cache; the SSD's copy at 6,144 served both.) A request that starts from a kept prefix repeats the request
  that kept it bit for bit, through the prompt cache's copy and through the file (48 tokens' log-probabilities,
  compared with `array_equal` on the real weights). A prompt read to a kept prefix and on is the same arithmetic as
  a prompt read whole in another arrangement of the keys: `_run` reads the first part into a single text's cache,
  and the batch's takes it from there, where a whole read goes through the batch's alone, and the sliding layers'
  windows are laid out differently in the two. In bfloat16 that rounds differently: with the same 48 tokens fed to
  both after a 2,446-token prompt, the top token was the same at 46 positions, the distributions 0.005 nats apart on
  average (0.029 at most), and the greedy texts parted at the fifth token. A conversation's checkpoints have always
  had this property. `LOCALS_TEXT_CHECKPOINTS=0` reads text prompts whole.

Through the server, 256 tokens at temperature 0, all requests writing: 34.8, 57.0, 81.5 and 94.4 tokens/s for 1, 2, 4
and 8 at once, mlx-lm's generator on the same build 16.4, 30.9 and 49.3 for 1, 2 and 4. Against Inkling 2 Mini, the
base model predicts plain text 2.5 to 6.7% better (five texts) and is no better at patterns shown by example or at
continuing a text ([the numbers](../benchmarks/README.md#13-thinking-machines-inkling-2-mini-m4-pro-24-gb)).

Others' numbers for this model, none measured here: EXO Labs reported 210 tokens/s on a 96 GB M5 Ultra and 125 on a
48 GB M5 Max for "an upcoming Apple Silicon inference engine, with DSpark" (posted on X; engine, quantization and
method unpublished as of 2026-11-21); oMLX 83 tokens/s on an M5 Ultra with the draft model and 40 on an M3 Ultra
without; llama.cpp 30 on an M5 Pro with 64 GB. This Mac is an M4 Pro with 24 GB.

**Grammars** are walked (`locals/walk.py`): `inkling.fuse` sets `walk_constraints`, which the server's engine reads
as `--walk` (`LOCALS_WALK=0` turns it off). A token table is 7 bytes a state a token: 1.3 GB on the host and 0.4 on
the GPU for one set of tools over 201,024 tokens, 3 s to make, beside 15.6 GB of weights. Walked, a grammar is its
automaton (512 bytes a state) and the mask is computed each step. A request alone still gets a walked grammar's
forced spans in one pass, and drafts under it are tried on the host's automaton (`WalkController.draft_step`). Tool
calls are typed by default (`formats.Inkling.typed_call`, `LOCALS_TYPED_TOOLS=0` turns it off): the parameters sorted
by name (the template's order, see Agents), required ones present, values of their types, so everything between two
values is forced text. The
first request with a set of tools: 2.0 s to the first token where the tables took 6.6; after it 45 to 52 tokens/s.


## Qwen4-35B-A3B (`models/qwen4_moe.py`, `qwen4_fast.py`)

Alibaba's Qwen4-35B-A3B (`Qwen/Qwen4-35B-A3B`, model type `qwen4_moe`): 35B parameters in 40 layers, about 3B of them
read a token, a 20B table of n-gram embeddings, a 2B head that drafts tokens, and a vision tower Locals leaves out.
No mlx-lm release has it. `models/qwen4_moe.py` is written from transformers' `modeling_qwen4_moe.py` with MLX
operations, under the release's parameter names (`Model.sanitize` renames them to mlx-lm's Qwen3.5 layout), and the
drafting head, which transformers leaves out, as vLLM and SGLang compute it. It was not compared with transformers
number by number (the Mac it was written on has no PyTorch): its hashing, hyper-connections and attention masks are
checked against NumPy in `tests/test_qwen4.py`, and the build answers questions and finds a fact placed in 14,000
tokens.

**The model.** The hidden state is four residual streams of 2,048 (8,192 wide). Each sublayer reads them through a
hyper-connection (`GatedResidual`: an RMS norm a stream, a low-rank 8,192 to 256 to 8,192 sigmoid mix, the mean
over streams) and its output is added to each stream with a weight of its own; a last one mixes the streams for the
output layer, with no final norm. 30 layers are Qwen3.5's gated delta layers with a sigmoid output gate; 10 are
attention with an indexer (4 query heads, one key head of 128; keys pooled in groups of four) that picks the 512
groups a query reads, plus the unfinished group before it, so under about 2,050 tokens it is plain causal attention.
Every layer routes a token to 8 of 256 experts and adds a gated shared one. The second layer adds n-gram embeddings:
16 hashes of the last two and three tokens, each a row of the table.

**The build.** The release is 113.6 GB in bfloat16. `python -m locals.convert_qwen4` downloads a file, converts it
and deletes it (resumable; sha256 checked): routed experts 3-bit, their down projections 4-bit in the 20 layers
mlx-lm's mixed_3_4 recipe gives more bits, the embedding, the output layer, the routers, the shared experts' gates,
the hyper-connections, the n-gram layer's projections and the indexers 8-bit, every other linear layer 4-bit: 17.5
GB with the drafting head (`model-mtp-*.safetensors`, 0.4 GB in memory). The n-gram table is not in the weights:
160,003,584 rows of 128 as int8 with a scale a row (`ngram.i8`, 20.5 GB; 0.65% relative error), mapped from the
SSD. `NgramTable` reads a token's 16 rows with `os.preadv` on 16 threads and keeps the last 65,536: 0.65 ms a token
cold, 0.02 warm. In memory: 17.1 GB of weights, 17.5 with the head, which leaves a 24 GB Mac little: with 4 GB of other apps open,
13% of its memory was free after loading and 7% after a request with tools (no swap written).

**Caches.** A flat list, a layer's entry then its second where it has one: a gated delta layer's two arrays;
attention's keys and values, then the indexer's as a KV cache too (a key a token, and each finished group's pooled
key at the group's last column), so the engine's merge, filter, trim, padding and rewind work on it unchanged; the
n-gram layer's conv window and last tokens, kept as a gated delta layer keeps its state per token. With the
drafting head, three more at the end (`Draft.cache_entries`).

**A token's step** (`qwen4_fast.fuse`, which `fuse_model` calls for this model alone). Hyper-connections: the
group norm with the add before it in one kernel, the low-rank mix as two 8-bit kernels for up to 16 rows (MLX's
products for prompts), the weighted add into the streams. Experts: the router and the shared gate in one product, a
routing kernel, `moe.experts_up` and `experts_down(raw=True)` on the 3- and 4-bit experts, and one kernel for the
weighted sum, the shared expert and the add. Gated delta layers: two products and `gdn_kernel.py`'s step with a
sigmoid gate (template `SG`). Attention: q, k and v in one product, a kernel for the heads' norms and rotary
positions, and past the 2,048-token budget two kernels that score the groups and copy the chosen keys and values
out of the cache, where the module masks every key. `Body.hand_over` gives the GPU each layer as it is built
(`mx.async_eval`): building a step's 900 kernels takes Python 4.5 ms, during which the GPU otherwise waits (17.4 to
12.9 ms a token on an M4 Pro). For 3 to 16 rows a 4-bit projection takes the fastest of `kernels.py`'s kernels
where this GPU's tune cache has timings for its shape; Qwen4 itself is never tuned and not routed by
`enable_small_m` (`lm.patch`, `Runtime.__init__`, the service's idle tuner: tuning beside its 16 GB of weights left
a 24 GB Mac 13% of its memory). Fused layers equal the plain modules to 4e-7 in float32; in bfloat16 they are as
near a float32 copy of a layer as the modules are.

**The drafting head** (`qwen4_moe.Draft`, `qwen4_fast.bind_draft`). One attention layer of its own that reads the
model's four streams at a position with the embedding of the token after it; its mixed output through the model's
output layer is the token after that, and a draft further ahead is the same layer on its own streams. `Draft.bind`
makes it the model's draft model as Inkling 2's is (`lm.mtp`): every pass of the model writes the head's keys
(`absorb`, from `Body.streams`), `draft` gives up to `depth` (2) greedy tokens with the probability of the drafts
so far together and stops at `draft_min_p` (0.6), and the engine checks them in one pass for a request alone and
takes back what the model did not write (`_solo_model_draft`, `_solo_rewind`; `qwen4_fast.drafts_ok`). A pass of 1,
2 and 3 tokens takes 13.7, 18.6 and 22.7 ms on an M4 Pro and a draft 2.95 ms a token, 2.5 of them the 248,320-token
output layer. Passes of different widths round differently in bfloat16, so text written with drafts and without
agree until a near-tie between two tokens (the first 77 of 200 tokens in one check). `LOCALS_QWEN4_DRAFT=0` loads
no head (prompt states saved on the SSD are kept apart, `@nodraft`); `LOCALS_QWEN4_DRAFT_MIN_P`,
`LOCALS_QWEN4_DRAFT_DEPTH`, `LOCALS_QWEN4_DRAFT_TOKEN_COST` and `LOCALS_QWEN4_DRAFT_MODEL_COST` set what the engine
weighs a draft by. [The numbers](../benchmarks/README.md#14-alibabas-qwen4-35b-a3b-m4-pro-24-gb).

**A prompt's pass** (`FusedLayer.__call__` for `READ_ROWS` = 128 rows or more). The state a token leaves is small
(keys and values of two heads in ten attention layers and the indexer's: 25.6 KB, `kv_bytes_per_token`), and what
limited the context on a 24 GB Mac was the pass itself: 1.4 to 1.7 GB over the weights for 1,024 tokens, with 2.5 GB
beside the model. Two things held it. A layer's cache was evaluated at the pass's end, and until then each kept what
it was cut from (a gated delta layer's last inputs: the whole pass's, 14 MB a layer); and a layer was handed to the
GPU without waiting for the one before, so the buffers of all forty were allocated at once. Now a layer's cache is
evaluated with the layer (`_held`: 1.0 GB), and where the weights leave under 8 GB of the GPU's limit the pass waits
for each half of a layer (`read_waits`, `LOCALS_QWEN4_READ_WAIT`): 0.36 to 0.7 GB (1.1 GB after 16,000 tokens), at
619 tokens/s where not waiting reads 648. The n-gram layer's gate is a dozen float32 arrays of the four streams
(0.66 GB for 1,024 tokens), and a token's gate reads that token alone, so it is made `PLE.SLICE` = 128 tokens at a
time. The two projections before it stay whole: a matrix product of fewer rows rounds differently, and the pass
must give the same numbers. `tests/test_qwen4.py` compares the pass in pieces with the pass in one, bit for bit, in
its output and every cache. Through the server on a 24 GB M4 Pro (19 December 2026): documents of 930 to 31,497
tokens read at 506 to 612 tokens/s up to 7,708 tokens, 535 at 15,373, 489 at 23,099, 438 at 31,497, 95 of 96
questions about them right, the first token of a follow-up question after 0.19 to 0.33 s, the Mac 5% free at the
lowest; at 31,497 tokens one follow-up in two is read again (no room for a second copy of the state), and a
40,000-token document was stopped at 4% free.

## ZAYA1.5-8B-Diffusion (`models/zaya.py`, `zaya_fast.py`)

Zyphra's ZAYA1.5-8B-Diffusion (`model_type: zaya`; ZAYA1's network, which transformers has as `ZayaForCausalLM`)
is 40 layers of two halves. **Compressed convolutional attention**: 8 query heads and 2 key heads of 128, made by
a causal convolution over the token's raw projections and the two tokens' before it (a depthwise pair of taps,
then a pair of 128 x 128 matrices a head) plus a residual of the raw projections; both scaled to length sqrt(128),
the keys by a learned temperature, and rotated in their first 64 numbers. Half of a value is the token's own
projection and half the previous token's. **A mixture of 16 experts of which a token takes one**: a router reads
256 numbers of the token plus the previous layer's 256 through a small MLP and picks one of 17 classes (the last
skips the experts), and the expert's output is weighted by that class's probability. The residual stream is
float32; each half's output goes back through a scale and a bias of its own. So besides keys and values (40 KiB a
token) a text's state is two tokens' raw projections and one delayed value a layer: the cache is a `KVCache` and
an `ArraysCache` a layer, which the engine batches, merges and takes back as any model's.

**The model drafts for itself** (the release's "single-forward" decoding; transformers leaves it out, vLLM's
`vllm/models/zaya` has it). A pass can run a *canvas* of 16 mask tokens at the positions after an anchor token: they
attend to the text up to the anchor and to each other in both directions, and continue the anchor's convolution
state without changing it. Canvas row r's last hidden state, through a draft head (an output layer of its own),
predicts the token at its position; a rank-256 Markov head adds a bias from the token drafted just before, and the
logits are divided by 0.6. `models/zaya.py` has the model, the canvas and `single_forward`, the decoding written
plainly: a pass feeds the last committed token, the 7 drafts made from the last canvas, and a new canvas; the
model's own logits at those rows keep the drafts it would have written and replace the first one it would not.
At temperature 0 a draft is kept if it is the model's choice; at a temperature a draft drawn from q is kept with
probability min(1, p / q) and a refused one is replaced by a draw from max(p - q, 0), so every token follows the
model's distribution p.

**The build** (`python -m locals.convert_zaya`; `--model zaya` makes it on first use: `defaults.zaya_build`,
`app.make_zaya`): the 19 GB bfloat16 release a file at a time into 5.9 GB. The experts (8.05B of 8.84B parameters)
4-bit; attention's projections and the embedding (tied with the output layer) 8-bit; the routers, the convolutions,
the norms and the scales as released, so a token's expert is the release's choice but for the layers before it; the
draft head's output layer 4-bit and the Markov head's factors 8-bit (they only draft).

**A pass in kernels** (`zaya_fast.Fast`, for up to 32 rows of a cache without padding; a prompt and rows of
different lengths go through the modules). The modules are many small MLX operations a layer, and a one-token
pass spent 32 ms of an M4 Pro on them where its matrix products alone take 5.5. A layer is now about 14
operations: `resnorm` (a half's output scaled into the float32 residual, and the norm of the sum), one 8-bit
product for the four projections, `cca` (both convolutions, the residuals, the norm, the rotation, the values and
the state after the pass: a threadgroup a token and head), MLX's attention with the query heads grouped as it
takes them (8 rows at a time: its own kernel takes no more, and its fallback was twice as slow over 20,000 keys),
`route` (the router's MLP, softmax and choice: a threadgroup a token, with MLX's own erf), and `moe.experts_up` /
`experts_down`, in which rows that share an expert read it once. A canvas's keys are written after the text's in
the cache's buffer and cut off again after the pass, so one attention call serves text and canvas rows under a
mask. Layers are handed to the GPU as they are built. Past 3,072 cached tokens a pass waits for the one before it:
a buffer the GPU still holds is copied whole when written (800 MB a step at 20,000 tokens). In float32 on the real
weights the kernels and the modules agree to 3e-6; in bfloat16 each is 1.3 to 2% from float32 and they round
differently, so greedy text leaves the modules' at the first token whose two best logits are a bfloat16 step apart.

**Drafts in the engine** (`zaya_fast.SingleForward`, the model's `mtp`; `HybridBatchEngine._solo`): for the
request running alone, a pass carries the canvas and verifies the drafts made from the last one; refused drafts are
taken back as any model's. Two things differ from the release's servers, both because drafts need not be exact:
a canvas serves until the text has passed its rows (a new one every second pass, where a server runs one every
pass), and drafting is weighed in steps: on an M4 Pro a canvas costs 2.25 steps of one token, a row more 0.18 and
making 7 drafts 0.95 (more with a long cache), so a pass with a canvas must keep 5 drafts to pay. A request's
passes go on while they gain and pause for 64 tokens (twice as long each time in a row) once they have lost a step
and a half; the first try is after 16 tokens. A prompt-lookup draft, which costs no canvas, is taken where one
matches. `LOCALS_ZAYA_DRAFT=0` runs a token a step; `LOCALS_ZAYA_CANVAS_REUSE=0` a canvas every pass;
`LOCALS_ZAYA_ROWS`, `_DRAFTS`, `_FIRST`, `_PAUSE`, `_SLACK`, `_DRAFT_TOKEN_COST`, `_CANVAS_COST` and `_DRAFT_COST` set
the rest (the costs are an M4 Pro's: another GPU's differ and are not measured when the model loads).

Tool calls are Qwen3.5's inside `<zyphra_tool_call>` tags (`formats.ZayaXML`; the template ends every call with a
newline, which the grammar allows after the last one). ZAYA is neither routed to the small-batch kernels nor tuned.
[Numbers](../benchmarks/README.md#16-zyphras-zaya15-8b-diffusion-m4-pro-24-gb).

## Qwen3.8-Flash-Next (`convert_qwen38.py`, `qwen38_check.py`)

Alibaba's Qwen3.8-Flash-Next (`qwen4_exp` in its config) is the architecture above at other sizes, so it runs as
`qwen4_moe` with the same code: 48 layers (36 gated delta, 12 attention), 2,560 wide in four streams (10,240), the
hyper-connections' rank 320, 512 experts of 640 hidden units with 10 routed and one shared, 48 value and 16 key heads
in a gated delta layer, 24 query heads in attention, a 20M-entry n-gram table (320,001,536 rows of 160) and the same
drafting head. A token uses 6.4B of its 125B parameters. **The whole model has not run here, nor anything on a Mac
that holds it**: it was written on a 24 GB Mac against a stand-in (below), with the release's small files and three
of its 131 weight files for what a stand-in cannot say ("On the release's own files", below), and
`python -m locals.qwen38_check` is how the first Mac that holds it says what is true there.

**By the Mac's memory** (`defaults.qwen38`, `app.make_flash`). `--model qwen3.8` is this model's build on a Mac with
128 GB of memory or more (the folder and the bits the converter chooses there: `~/models/Qwen3.8-Flash-Next-MLX-8bit`
from 256 GB, `...-4bit` below; a whole build of other bits, made by hand, where that one is not there) and
`mlx-community/Qwen3.8-27B-4bit` on a smaller one. A build is whole once it has its `config.json`, which the converter
writes last; until then the first command that names the model runs the converter in a process of its own
(`fetch_model`), and a stopped run goes on at the next command. `qwen3.8-flash` is the build on any Mac, refused with
the reason where the memory is under 128 GB; `qwen3.8-27b` is the 27B on any Mac. The 27B is not this architecture
but Qwen3.5's (64 layers, 48 gated delta and 16 attention, 5,120 wide, dense), so it runs on the Qwen3.5 path and
says nothing of the code in this section: the model that does, on a Mac that cannot hold Flash-Next, is
Qwen4-35B-A3B. `tests/test_qwen38_real.py` (`LOCALS_QWEN38_REAL=1`) asks whichever model `qwen3.8` is on the Mac,
then Qwen4-35B-A3B's build, ten questions with one right answer each through the server. On a 24 GB M4 Pro (9 December
2026, other apps holding 4.6 GB): Qwen4-35B-A3B's build passed the eight it has room for (a fact continued, a sum, a
timetable thought through, a tool called and its result used, an answer in a JSON schema, a stream equal to the reply,
code that ran, no traceback), at 23 to 66 tokens/s, and its four requests at once took the Mac to 4% of its memory
free, where the test stops the server; the 27B (15.0 GB of weights, loaded in 13 s) answered the same seven questions and
four at once in its best run, at 13 to 15 tokens/s for the longer replies, then went to 3% free reading 5,250 tokens
(4% reading 1,390) and was stopped; in other runs it wrote 1 to 3 tokens/s and was stopped at four at once: with under
5 GB left beside it, that Mac holds it and no more. The two tests that need room are skipped where under 6 GB is left. The server's memory
guard counts the GPU's limit, not what the Mac's other apps hold, which is why the test watches the Mac itself.

**The release and the build** (`convert_qwen38.py`). The release is 185.5 GB in 131 files. Its experts are a tensor
each (73,728 of them; a projection's 512 in one file, a layer's across two) of 8-bit floats (FP8 E4M3: a sign, four bits of exponent, three of
mantissa) with a scale for each block of 128 x 128 (`weight_scale_inv`: the weight is the byte's value times it,
checked on bytes of the release: scales near 1.3e-4, values to 448); the n-gram table is 8-bit floats with one scale
(`weight_scale`); everything else is bfloat16 under Qwen4-35B-A3B's names. The converter reads the files' headers
itself (MLX does not load 8-bit floats), decodes and quantizes 32 experts at a time, stacks a layer's 512 once the
last has come (what a later file needs of an earlier one is saved beside the outputs, so a stopped conversion
resumes), refuses weights whose size says the scale was applied the wrong way round, and at the end a release that
left a layer without one of its experts' three projections. The bits are two choices: the experts' and the shared
experts' (`--expert-bits`), and the other large layers', which are the gated delta layers' and attention's
projections (`--bits`); the rest is Qwen4-35B-A3B's recipe. On a Mac with 256 GB of memory or more both default to
8, the release's own width (136 GB of weights); on others to 4 (73 GB). What each buys and costs is under "On the
release's own files". It says what it will write and stops before the first download if the disk has no room for it.
The hub's listing it downloads by was read as it reads it: 131 weight files, 185.52 GB, each with its sha256. The n-gram
table is not converted at all: `ngram.f8` is the release's bytes, and `NgramTable` reads a row as its bytes' values
times the scale in `config.json`, exactly. On a Mac whose memory is four times the table (51 GB) a thread reads the
file through once when the model loads, so its rows come from the file cache.

**The same computation.** In transformers this model's classes (`qwen4_exp`) are the ones Qwen4-35B-A3B's inherit
unchanged (`class Qwen4MoeTextModel(Qwen4ExpTextModel): pass`; the two generated model files differ in docstrings
and one pattern for ignored keys), so the code here that was checked on Qwen4-35B-A3B's real weights is this model's
too, at other sizes. Its config has Qwen4-35B-A3B's keys, every one, with other sizes in 14 of them.

**On the release's own files** (7 December 2026; the small files and files 2, 3 and 5 of 131, 4.4 GB, fetched by
the converter's own download with each file's sha256 checked, 40 s a file):

- *The tokenizer and the chat template.* The vocabulary, the merges and the 33 special tokens are Qwen4-35B-A3B's,
  id for id; the tokenizer normalizes text to NFC first, which Qwen4-35B-A3B's does not (44 of 46 texts, 306,842
  tokens, gave the same ids; the two written with combining accents gave the ids of their composed forms). The
  build carries the release's files, so it tokenizes as the release does. The template is not Qwen4-35B-A3B's: it
  takes the efforts xhigh (its default), medium and low and raises on any other, opens a think block in the prompt,
  and writes calls as `<tool_call><function=...>`. Through the server's own code it is read as `qwen_xml` calls with
  thinking open; a request's effort goes to the nearest the template takes (none, minimal and low to low, high and
  max to xhigh; thinking off closes the block empty); prompts with a system message, tools, a call and its result
  render and tokenize back to their text. The server itself, on a full-size stand-in carrying these files, answered
  29 requests with no error: each effort from none to max (prompts of 28, 52, 26 and 64 tokens for off, low, medium
  and xhigh with a short system message), thinking switched by the template's own flag, tools with and without
  thinking, a call and its result in the history, an answer in JSON, text that is not NFC, streams whose thoughts
  come as reasoning and whose answers as content, Anthropic's and Ollama's APIs, four requests at once.
- *The names.* The model made from the release's own config has 1,211 parameters and its drafting head 32: the
  release's index, its 151,756 language tensors under the build's names, has exactly those, none more or fewer.
- *The converter.* Three files in 10 s on an M4 Pro (so the download is the conversion's time). The experts' bytes
  decode as the format's rule says (checked on experts 0, 255 and 511 of each projection, with the rule written out
  separately from the converter's table); their weights have an RMS of 0.012 to 0.014; no byte of an expert or of
  the table is one of the two that are not numbers. The 11 tensors kept as stored are the release's values exactly,
  the two parts of the n-gram table are its bytes (the scale 1.993e-4, a decoded RMS of 0.0075, no empty row) and
  `NgramTable` reads their rows as bytes times scale. A conversion stopped after its first file and run again wrote
  the same files, byte for byte.
- *A whole layer of real weights.* Those files hold all of layer 0's experts half and all of layer 1's gated delta
  half, 63 arrays that make one whole decoder layer. Loaded as the build, every part took its fast path
  (`FusedQwen4Layer`, the experts', the gated delta layer's and both hyper-connections' kernels). On random streams,
  a 6-token pass and 18 single steps: the kernels in bfloat16 are within 3% of the build's own modules in what the
  layer adds to the streams (bfloat16 beside float32 in the modules alone is 4%: the streams' own rounding).
- *What the bits cost.* The same modules with the release's weights (experts decoded from their bytes, the rest as
  stored), in float32, on the same inputs:

  | | Gated delta layer's output | Experts' output | Experts' weights |
  |---|---|---|---|
  | 8 bits | 1.6% | 6.1% | 0.8% |
  | 4 bits | 20.4% | 15.4% | 9.7% |
  | 3 bits (experts) | | 30.0% | |

  The 6.1% is the router: its 8-bit weights pick another tenth expert for 2.8% of a token's ten on random inputs,
  whose scores are nearly level. Random inputs are a quantized weight's hardest case, and 4 bits is what
  Qwen4-35B-A3B's build has for these layers (3 for two of its experts' projections, a weight error of 21%) while
  writing right answers, so this does not say the 4-bit build writes worse text; it says which build is the model as
  released. The stand-in's step on the M4 Pro is 26.8 ms with both at 4 bits, 30.8 with the experts at 8, 36.5 with
  both at 8: hence 8 for both where memory is plentiful, and `--expert-bits 4 --bits 4` for speed. The experts at 8
  with the rest at 4 pays for the smaller of the two differences.

**The stand-in** (`qwen38_standin.py`). The release's files, tensor names, shapes and number formats with random
weights and as few experts a layer as asked. Made at the model's size it has the release's 151,756 language tensors
exactly, by name, type and shape (`tests/data/qwen38_release_tensors.txt` is the release's, from its files' headers;
a test compares them). A token's step reads the 10 experts a layer it picks, whichever they
are, so a stand-in with 32 experts a layer does a step's work and reads a step's bytes in 8 GB. It is what the
converter's test converts (a small one), and what times a Mac without the weights. Its prompts are a best case: a
prompt of the real model reads up to 512 experts a layer where the stand-in has 32. What 32 experts cannot show was
checked on a stand-in of 4 layers with all 512 of the real size: the converter stacks a layer's 512 from its two
files, the routing kernel picks exactly the 10 largest of its 512 logits for 1 to 16 rows, the expert kernels read
the first, middle and last experts of the 0.84 GB tensors as their dequantized weights (to 0.4%), and a prompt reads
at three quarters of the 32-expert stand-in's speed. The n-gram table is read at its real size in a test (a sparse
51.2 GB file, rows past 2^35 bytes, the release's own hashing numbers).

**The 8-bit build at the model's own sizes.** The default build on a Mac with 256 GB or more has every large layer
at 8 bits, where a layer's stacked experts are tensors of 0.84 GB and, joined for the first kernel, 1.68 GB: the
largest arrays a step reads from. On a stand-in of 2 layers with all 512 experts of the real size at 8 bits: the
expert kernels read experts 0 to 511 as their dequantized weights, to 0.4% in the first product and 0.25% in the
second, for 1, 2, 8 and 16 rows; a layer's experts half through the kernels is within 4 to 5% of the modules in
bfloat16 (the streams' rounding) for every row whose router has a clear tenth expert, over rows that picked all 512;
loading takes 1.2 times the build's size at its peak for those 2 layers, which is one layer's experts being joined
(1.6 GB), not a share of the whole, so the 136 GB build needs about 138 GB while it loads. On a stand-in of 24
layers at 8 bits carrying the release's tokenizer the server answered the 29 requests above again, six forced tool
calls at once all parsed, and `locals run`'s agents ran their tool loops three at a time with each agent's earlier
conversation taken from the prompt cache (the weights are random, so they solved nothing).

**Kernels for these sizes.** Three of Qwen4-35B-A3B's kernels split their work by sizes this model does not have,
and each fell back to MLX's own operations without saying so (and with them the replayed step below, which needs
the kernels). The stand-in's step on the M4 Pro is 28.3 ms that way and 26.5 with what follows; a pass of four
tokens 60.5 and 58.6; the stand-in with a third of the work, which stands for a faster GPU, 16.3 to 17.7 ms and 12.8:

- the experts' first kernel gave a lane a group of 64 inputs, 32 lanes for 2,048; 2,560 is 40 groups. `_UP_WIDE_SRC`
  (moe.py) gives a lane `D / 256` chunks of 8 inputs in a row, whichever groups they are in.
- their second took a number of groups that is a power of two; 640 hidden units are 10. `_DOWN_WIDE_SRC` gives a row
  16 lanes of 5 chunks.
- the hyper-connection's second product gave a stream's 8 lanes a whole number of groups each; a rank of 320 is 5.
  `_UPMIX_ANY` (qwen4_fast.py) shares a row's 80 words among them.

Other models' calls do not reach them (`experts_fit(wide=True)` is Qwen4's), and Qwen4-35B-A3B keeps the kernels it
had. Each is checked against the same quantized weights in float32 (`tests/test_qwen38.py`).

**A step's fixed cost.** A token's step is 2,100 operations (543 of this file's kernels, 291 quantized products, the
rest small). On an M4 Pro making them took Python 5 ms and launching them takes MLX 6 to 7; the GPU's own work for
this model is longer there (a step is 26 ms), so the fixed 10 ms mostly hides behind it. On a GPU three times as fast
it does not: a stand-in with the same layers and a third of the work a layer (so the same operations, each a third
as long) steps in 12 to 13 ms on the M4 Pro, and one with almost no work in 9 to 10. That fixed cost, on a Mac Studio's
slower cores, is what bounds one request's speed there, whatever the GPU. Two things follow in the code:

- `FusedLayer._replayed`: for up to 16 rows a gated delta layer's whole step is one function of (streams, its two
  states) that MLX traces once and replays (`mx.compile`), as is the half of an attention layer after its attention.
  The same kernels on the same weights, so the same numbers (a test compares the bits). Python's share fell from
  4.8 to 2.3 ms a step. `LOCALS_QWEN4_COMPILE=0` turns it off.
- `calibrate`: on a GPU other than the M4 Pro's the model takes a second or two when it loads to measure, on made-up
  tokens, how often the layers should be handed to the GPU (every layer where the GPU is the limit, less often where
  the calls themselves are), what a token more in a pass costs and what a draft of the head's costs, and sets the
  head's depth and the probability its drafts stop at from them (a draft is worth making while the head gives it more
  than it costs: the M4 Pro's 0.3 + 0.2 gave the 0.6 that was best there). `LOCALS_QWEN4_CALIBRATE=0` keeps the
  constants.
- `_GROUPKEY`: the indexer's key of each group of four tokens that ends in a pass (the mean of its raw keys, their
  norm, rotary positions) is one kernel where the module made 50 operations a layer, every fourth step and in every
  pass of four; a pass's mask for one text is four operations (`FusedAttention._plain`). A pass of 4 tokens made
  3,505 operations and makes 2,593: with almost no work a layer it took 1.5 steps and takes 1.15. Qwen4-35B-A3B's
  passes of 4 and 8 tokens went from 28.9 and 46.3 ms to 28.2 and 44.6, its text unchanged.

The shared expert can also be a slot of the routed experts' kernels (`LOCALS_QWEN4_SHARED_SLOT=1`, where it is
quantized as they are: 1,845 operations a step for 2,085). Off by default: on the M4 Pro it was 0.5 ms of a step with
almost no work a layer, nothing with a third of the work, and 0.2 ms more with all of it.

**Checked on the stand-in through the server** (4-bit, an M4 Pro): requests alone, streamed, sampled, with tools,
four at once (128 tokens in 2.6 s), a 4,170-token system prompt read once (13.4 s) and then taken from the prompt
cache (0.7 s for the next question, past the attention's budget of 2,048 tokens), the drafting head tried and its
unsure drafts dropped; 13 requests, no errors, also with the settings measured at load; a 32,263-token prompt read
at 250 tokens/s and reused from the cache. In float32 at the model's sizes, a text read by passes of four tokens of
which three are taken back each time (a rejected draft) gives the logits of the text read a token at a time, to the
last digit printed, for 40 steps. A token's step is 26.7 ms at
1,000 tokens and 27.8 at 6,000. With the experts at 8 bits a step is 30.8 ms, with every large layer at 8 bits
36.5; every layer on its fast path in each.

**What to run on the Mac** (`qwen38_check.py`): the stand-in (at the bits the converter would give that Mac's build,
or `--expert-bits` and `--bits`: run both widths to see what 8 bits cost there) or a build, loaded as the server
loads it; the report
says the chip, the step and passes of 2 to 8 tokens, the CPU's share of a step (making the operations, handing them
over), what `calibrate` chose, each layer's path (and exits nonzero if one is off the fast path), and for a real
build a fact and a little code in the model's words.

Not done: a run of the whole model on its real weights (so the text it writes is not checked, nor either build's
quality on a task; 128 of the 131 files have not been read, though their headers have, and the converter treats
each as it did the three); anything on an M3 Ultra; the vision tower. The n-gram table's order of parts is
Qwen4-35B-A3B's because the code that reads it is.

## Muse Glimmer 1.5 (`convert_muse.py`, `muse_fast.py`, `models/muse_glimmer.py`)

Meta's Muse Glimmer 1.5 (`model_type: muse_glimmer`, released 2026-12-18; mlx-lm 0.32.2 has the architecture, from
Muse Glimmer 1.0) is a dense model of 29.6B parameters, 1.8B of them a vision encoder that Locals does not run:
52 layers of width 6,656, each an attention of 32 query heads and 2 key heads of 128 whose output passes a gate
(`attn * sigmoid(gate_proj(x))`) and a SwiGLU feed-forward of width 19,968, with a norm before and after each half.
Three layers in four attend to the last 2,048 tokens with rotary positions and the fourth to everything with none.
The output layer is not the embedding (202,048 rows each), and the logits are its product times
`output_multiplier` (0.196), then capped at 20 by a tanh. Every token reads every weight: 25B of them, 12.5 GB at
4 bits, where Qwen4-35B-A3B reads 3B. So one request writes at the speed the Mac's memory is read, in any
engine, and what an engine can add is in several requests at once, in what it keeps, and in what it does not copy.

**The build** (`python -m locals.convert_muse`; `--model muse-glimmer` makes it on first use:
`defaults.muse_build`, `app.make_muse`). Meta released the model three times: bfloat16 (59.6 GB), and two 4-bit
versions trained by quantization-aware distillation from it, of which `meta-models/Muse-Glimmer-1.5-30B-INT4` (16.0
GB) is the one for hardware without NVFP4. Its language model is 418 packed tensors: a byte for two 4-bit codes,
and a float16 scale and offset for every 256 weights of a row, w = (q + offset) * scale. The converter reads the
three language-model files (14.4 GB), each downloaded, checked against the hub's sha256, converted and removed,
and rounds no weight again: the codes' bytes are written as they are (MLX packs eight weights into a 32-bit word
in the same order), each scale is written for its two groups of 128, the largest MLX's kernels take, and MLX's bias
is scale * offset in float16. That product is the one thing rounded (to 11 bits of up to 22): the build's weights
are within 0.07% of the release's formula, where the release's own rounding of them to bfloat16 is 0.17%. Meta's
note for converters gives +3.1 to +3.7% of perplexity for quantizing the dequantized weights again in groups of 64
(published, not measured here). The norms are the release's in float16 (bfloat16 values, exact), so activations
are float16. A layer's scales and offsets are not always in its codes' file: those of a finished file whose codes
come later are kept apart (a few MB), and a later file that is needed early is fetched then. The build is 14.8 GB
(13.9 of codes, 0.9 of scales and biases; in groups of 64 those would be 1.7), and mlx-lm's own `muse_glimmer`
loads it as it is.

**In the engine** (`muse_fast.fuse`, which `fuse_model` sends the model to). Nothing of the model is joined or
copied. For other models `fuse_model` writes a feed-forward's two input projections as one matrix; for this one
that is 7.8 GB of new buffers beside the weights while the old ones are still held, and a 24 GB Mac swapped
(6 tokens/s through the server where the plain modules wrote 16). A prompt is read through MLX's 4-bit product and
never through a dequantized copy of a matrix (`kernels._dense_ok`; each would be 266 MB, and timing that choice
alone took the Mac to 1% of its memory free). The prompt cache is 0.5 GB where the weights leave the server's own
choice no room (`prompt_cache_bytes`). The engine's logits are the model's (`kernels.post_logits` applies the
multiplier before the cap: without it the cap was 1 for every likely token at once, and replies drifted and
looped). 

**Several requests at once** (`muse_fast.MuseLinear`). The engine's tuned kernels take groups of 64 only
(`kernels._tunable`), so the build's layers have a class of their own, which chooses between two kernels: MLX's,
which is the fastest for one to three rows, and `fragh` (`qmv_frag.launch_h`, now with the group size as a
parameter: its product for groups of 128 is its product for groups of 64 bit for bit), which reads each weight
once for all rows. Which one computes a shape at a number of rows from 3 to 32 is timed as the model loads
(`muse_fast.prepare`, some 8 s; one and two rows are MLX's). On an M4 Pro the feed-forward's matrices (19,968 x 6,656) go to `fragh` from 4
rows: 0.65 ms against MLX's 0.75, 0.70 against 1.30 at 8 and 1.10 against 1.85 at 16; attention's from 5 or 6;
the keys' and values' 256 outputs stay on MLX's. One row is 0.43 ms for a 66 MB matrix either way, about what the
memory gives. `LOCALS_MUSE_KERNELS=0`: MLX's kernel at every number of rows. A build of the model in groups of 64
(mlx-community's conversion of the bfloat16 release) keeps mlx's classes and is routed and tuned as any model's.
A grammar's masks come from the walk kernel, not from token tables (`walk_constraints`, as Inkling 2's: tables
over 202,048 tokens are a GB for a JSON schema).

**The uncensored one** (`--model muse-glimmer-uncensored`; `convert_muse --adapter`, `models/muse_glimmer.py`).
AtomicChat's release of the model is GGUF files with a refusal direction taken out of the weights, and the same
edit as a rank-1 LoRA for any build of the model (`Muse-Glimmer-1.5-30B-Uncensored-LoRA.gguf`, 9 MB): on every
layer's attention output and feed-forward output weights and on the embedding, 105 places, B a unit direction d
and A = -d'W, so that W + B A = (1 - d d')W: the output without its part along d, before the norm that follows
it. The LoRA was made from the bfloat16 weights; against the build's 4-bit ones its A is -d'W to a cosine of 0.988
to 0.997. So the build with the adapter adds nothing to weights it was not made from and rounds none again: it is
a folder that links the first build's weight files and holds the 105 directions (`model-adapter.safetensors`, 3
MB), and the model clears each output of its direction as it runs, y - d (d'y) with the product in float32
(`ClearedNorm`, `ClearedEmbedding`). That leaves none of the direction, where the LoRA's own A leaves what the two
sets of weights differ by. mlx-lm's `load_model` takes these classes for a folder whose config has such an adapter
(`models.register`); the engine's gates see the same module name for both. An adapter of another shape is refused.

**The reply's messages** (`formats.MuseGlimmer`). A reply is messages back to back, each
`<|start|>assistant to=RECIPIENT<|message|>` and its body: `to=self` is the model's reasoning, which it writes at
every effort; `to=user` the answer, which ends the turn; `to=commentary` text before a call; and `to=NAME` a call
of the tool NAME, `<atem:function_calls>` with `<atem:invoke name="NAME">` and one `<atem:parameter name="P">V
</atem:parameter>` a parameter. A message ends with `<|eom|>` when the turn goes on and with the stop token
`<|eot|>` when it does not. The server gives the reasoning as `reasoning_content`, the answer and commentary as
the content, and the calls as `tool_calls` with their values typed by the tool's schema; a reply cut inside a
header has no content. The template has no switch for thinking and takes an effort from low to xhigh
(`reasoning_effort`; it raises on any other value), so thinking off is its least effort, low, and a request's
effort is moved to the nearest it takes. A reply held to a JSON schema or a regular expression, or one that goes
on from a prefill, starts after the answer's header, which the prompt then ends with. The model's calls are
written in its own form and parsed; there is no grammar for them yet.

[Numbers](../benchmarks/README.md#17-metas-muse-glimmer-15-m4-pro-24-gb).

## Quantized matmul routing (`kernels.py`)

**Why.** MLX's quantized matrix-vector kernel runs one input row per threadgroup, so M rows read the weights M times. From M >= 6 (measured on an M2 Pro, for large matrices), MLX switches to a 32-row tiled kernel instead (`kernels.py`). With BM = 32 and a 2 x 2 simdgroup layout, a pass over 6 to 32 tokens costs as much as 32 rows (`mma_kernel.py`). Both kernels waste work at small M. Small M is the common case in Locals: forced spans and small decode batches.

**Patching.** `enable_small_m(enabled=True, model=None)` sets the process-wide `_enabled` flag (`kernels.enable_small_m`). Given a model, it also changes the class of every module whose type is exactly `nn.QuantizedLinear` or `nn.QuantizedEmbedding` to a cached subclass, `LocalsQuantizedLinear` or `LocalsQuantizedEmbedding` (`_patched_class`, `kernels.py`). MLX's own classes are never modified, so other models in the same process (the server's stock engine, a library user's own model) stay as mlx-lm makes them. Called without a model, it only flips the switch for every model patched so far, which allows an A/B comparison (`kernels.enable_small_m`).

**Call path** of a patched `QuantizedLinear` (`kernels._linear_call_inner`):

```
_linear_switch
  _enabled    -> _linear_call       -> _maybe_packed -> _linear_call_inner
                                                          tuned to MLX's kernel, unpadded -> mlx-lm's original __call__
                                                          _dense_ok  -> _dense_matmul   (rows >= PREFILL_M)
                                                          _eligible  -> _small_matmul   (tuned kernel choice)
                                                          otherwise  -> mlx-lm's original __call__
  not enabled -> _linear_call_plain -> _maybe_packed -> mlx-lm's original __call__
```

The first line is a fast path, for Flint's layers only (`fuse_model` marks them `_locals_direct`; other models route as before): where `_CHOICE` (final choices only; a deferred one is not stored there) holds MLX's own kernel for the shape at these rows and `_PAD` keeps the rows as they are, the call goes straight to MLX. The routing after it cost 4 us of Python a call against 0.6 for MLX's (two reshapes, `_tunable` twice, a dtype's name, three lookups), 0.8 ms of a one-token Flint step, which building and encoding its graph bounds; with the fast path, 1.4 us.

A tied embedding head goes through `QuantizedEmbedding.as_linear` -> `_embed_switch`. It takes only the small-row path, with no dense path and no packing (`kernels._embed_as_linear`).

**Which layers qualify.** `_tunable(mod)` requires a quantized linear or embedding with 4 bits, group size 64, affine mode, biases, and K divisible by 64. Other group sizes, and mxfp4 and similar formats, stay on MLX's kernels: tuning them crashed the load (`kernels._tunable`). The weight layout is MLX's affine 4-bit: `w` is `(N, K/8)` uint32 with the low nibble first, and `scales`/`biases` are `(N, K/64)` (`kernels.py`). `_eligible(x, mod)` also requires `MIN_M` (1) <= M <= `MAX_M` (32), where M is the number of rows after flattening all leading dimensions, and fp16 or bf16 activations (`kernels._eligible`).

**Dense prefill path.** At `PREFILL_M = 128` rows or more, a qualifying layer can be computed as dequantize + dense GEMM in the activations' own dtype instead of MLX's quantized GEMM (`_dense_ok`, `_dense_matmul`). Which one is timed on the GPU once per layer shape at `PREFILL_TUNE_M = 1024` rows and cached with the other choices (`_dense_prefill`, `_tune_prefill`; keys `NxKxP`): dense must be 5% faster, since it also needs the dequantized weights as a temporary. On an M2 Pro with MLX 0.32 it is 6-11% faster for the large shapes and level for the small ones (it was 1.5x with older MLX); MLX's quantized GEMM uses the neural accelerators of M5 GPUs (`quantized_nax.h` in MLX's kernels). The server times untimed shapes while idle and reads prompts densely until then; `locals tune` times them at once. `LOCALS_DENSE_PREFILL=1` always reads densely, `0` never. A bf16 model is not computed in fp16 on this path, because values above 65504 would become inf. Layers with more than `DENSE_MAX = 1 << 27` weights are excluded: a 248k x 2560 lm_head would need a 1.3 GB temporary.

**Row packing.** Inside `with packed_rows(B, L, lengths):` (a thread-local context), a linear layer applied to right-padded `(B, L, D)` activations gathers only the valid rows. It runs the matmul on those rows and scatters the result back into zeros, so padding costs no matmul work (`kernels.py`). Packing applies even when small-row routing is disabled (`_linear_call_plain`). Ragged batched passes use it. `hybrid_batch.py` is `HybridBatchEngine._forward`, the batch decode step, whose rows feed different numbers of tokens (called at `hybrid_batch.HybridBatchEngine.run` and `:1355`). `regions.py` is `RegionScorer.logprobs`, which scores candidate paths in one right-padded pass.

## Kernel families

The autotuner chooses among these for each (N, K, M, dtype). A choice is a tuple whose first element names the family. `_launcher` turns a choice into a closure with the template and grid precomputed, cached by `(choice, M, K, N, dtype)` (`kernels.py`).

| Family | Choice tuple | File | How it works |
|---|---|---|---|
| `mlx` | `("mlx",)` | MLX | `mx.quantized_matmul`, the baseline |
| `multi` | `("multi", VPT, R, NSG)` | `qmv_multi.py` | MLX's `qmv_fast` layout, with M input rows held in registers. Each weight word is loaded and converted once, then applied to all M rows. Nibbles are used in place with MLX's mask trick, x pre-divided by 1, 16, 256, 4096 (`qmv_multi.py`) |
| `v3` | `("v3", VPT, R, NSG)` | `qmv_multi.py` | No int-to-float conversions, which are slow on Apple GPUs. A masked nibble OR-ed into the mantissa of 2^23 gives `2^23 + q * 16^p` exactly, and a subtraction leaves the value, using full-rate instructions only (`qmv_multi.py`) |
| `frag` | `("frag", TN, NSG, SPLIT)` | `qmv_frag.py` | Computes `Y^T = W X^T` with simdgroup 8x8 matrices, dequantizing into the A-fragments in registers. No threadgroup memory and no barriers. The order of k is permuted so that each lane finds its 32 weights for a 128-wide chunk in one `uint4`, and every weight is read once (`qmv_frag.py`) |
| `fragh` | `("fragh", TN, NSG, SPLIT)` | `qmv_frag.py` | `frag` with half-precision fragments. Two nibbles become a `half2` through the exponent of 1024 (`v \| 0x64006400`), and one `half2` fma applies scale and bias. Activations are clamped to +/-65504 (`qmv_frag.py`, `qmv_frag.py`) |
| `fragq` | `("fragq", TN, NSG)` | `qmv_frag.py` (`launch_q`) | 8x8 matrices whose A side is the weights as 1 + q/16 in the activations' 16-bit type: a nibble in the top of the mantissa, exact, two of them (16 bits apart in one word) by one shift, one mask and one or. The B side is the activations as they are. A group's MMAs accumulate c = xsum + sum q x / 16 in float, and y += 16 s c + (b - 16 s) xsum, MLX's own qmv factoring (each group's input sums are summed once a threadgroup). A lane's two weights of MMA j are nibbles j % 4 and j % 4 + 4 of one word because column c of A stands for k = 8 (c / 2 + 4 (j / 4)) + j % 4 + 4 (c % 2). `launch` spends half again an MMA's arithmetic on dequantizing its two weights; this a quarter (`qmv_frag.py`) |
| `small` | `("small",)` | `kernels.py` (`qmm_small`) | Scalar FMA kernel that reads and dequantizes each weight once for all M rows. Measured on an M2 Pro, it beats MLX for 3 <= M <= 6 on large matrices and loses at M = 8 (`kernels.py`). Launch shape from `small_config(N)` (`kernels.small_config`) |
| `mma` | `("mma", BM, BN, BK, WM, WN, split)` | `mma_kernel.py` | MLX's `QuantizedBlockLoader` and `steel::BlockMMA` with BM = 8 (or 16) instead of 32. Every weight tile is dequantized once and applied to up to BM rows. MLX's headers are inlined from the installed wheel because custom kernels get no include path (`mma_kernel.py`) |
| `nax` | `("nax", "r", SN, WN, WK, TK, SPLIT)` or `("nax", BM, BN, BK, WM, WN, SPLIT)` | `nax_kernel.py` | The M5's neural accelerators (`mpp::tensor_ops::matmul2d`, 16 x 32 x 16 products). The register variant (`locals_qmm_naxr`, the one tuning picks): each simdgroup owns 32 or 64 output columns, reads its weights straight into registers (K renumbered so a thread loads 4·TK consecutive 4-bit weights of a row at once) and dequantizes them into the accelerator's operand, whose accumulators stay in their cooperative tensors for the whole K loop; WK simdgroups split K and add up once. The tile variant is MLX's `qmm_t_nax_tgp_impl` with 16-row tiles. Measured on an M5 Pro (macOS 27, MLX 0.32.3): one decode step's 4-bit matmuls 1.6-3.4x MLX's at 6 to 32 rows, timed per shape (whole decode steps not measured yet). Only where `nax_kernel.available()`: it compiles and checks a small case once; elsewhere (no Metal 4 tensor operations, as on macOS 15), or with `LOCALS_NAX=0`, it is no candidate, and a cached `nax` choice is read as `mlx` (`kernels._choose`) |

Notes on the families:

- In `frag`, `fragh` and `fragq`, M is a runtime input (`mcount`), and only `MT = (M + 7) // 8` is compiled in. One compiled kernel therefore serves eight row counts (`qmv_frag.py`, `qmv_frag.launch`).
- `fragq` is for Flint's layers only (fuse marks them `_locals_direct`; their tuning keys end in `flint`, as `…x8xbfloat16flint`, so every other model's layers, the same shapes among them, keep their own choices), and takes up to 16 rows of float16 or bfloat16 activations. Its outputs are not `frag`'s bits: it sums `s * sum q x + b * sum x` as MLX's qmv does, as close to the exact sum as MLX's kernel is (`test_fragq_is_the_exact_sum_as_closely_as_mlxs_kernel`).
- `SPLIT > 1` (split-K, used by `frag`, `fragh` and `mma`) divides K across threadgroups, writes float32 partials and sums them afterwards. This helps small matrices fill the GPU (`mma_kernel.qmm_mma`, `qmv_frag.launch.f`).
- Because `fragh` clamps activations to the fp16 range, it is a candidate only for fp16 activations. A cached `fragh` choice read back for bf16 activations is replaced by `mlx` (`kernels._choose`, `kernels._tune_shape`).

## Autotuning

### Per-shape tuning (`_choose`, `_tune_shape`, `_time_shape`)

`_choose(x2, mod)` looks up the choice in this order (`kernels._choose`):

1. The in-memory map `_CHOICE[(N, K, M, dtype)]`.
2. The tuning dictionary, under the key `"{N}x{K}x{M}"`, with `"x{dtype}"` appended when the dtype is not `float16`.
3. If the background tuner is deferring work (`_DEFER` set, `_TUNING` not set), it returns `("mlx",)` without remembering it, so a later lookup can find the tuned result.
4. Otherwise it tunes the shape now, under `_TUNE_LOCK`.

`_time_shape` builds the candidate list from these rules (`kernels.py`; `_tune_shape` only names the shape in its crash marker and calls it):

| Family | Row counts M | Other conditions | Candidates |
|---|---|---|---|
| `mlx` | all | none | `("mlx",)` |
| `multi` | M <= 4 | `K % (VPT*32) == 0`, `N % R == 0` | `_MULTI_CANDIDATES` = (8,4,2), (16,4,2), (8,2,2) |
| `v3` | 3 to 6 | `K % (VPT*32) == 0`, `N % R == 0` | `_V3_CANDIDATES` = (8,8,2), (8,4,2), (16,4,2), (16,4,4), (16,2,2) |
| `frag` | 1 to 32 | `K % (128*SPLIT) == 0`, `N % (8*TN) == 0`; SPLIT > 1 only when K >= 4096 | `_FRAG_CANDIDATES` = (2,2,1), (4,2,1), (2,4,1), (1,2,2), (2,8,1), (1,4,1) |
| `fragh` | 1 to 32 | as `frag`, fp16 activations only | same as `frag` |
| `fragq` | 1 to 16 | `K % 64 == 0`, `N % (8*TN) == 0`, fp16 or bf16 activations (`supported_q`) | `_FRAGQ_CANDIDATES` = (1,2), (1,4), (2,2), (2,4), (2,8), (4,4) |
| `small` | 3 to 6 (`MIN_M_SMALL`, `MAX_M_SMALL`) | N >= 4096 or K >= 4096 | `("small",)` |
| `mma` | 2 to 32 | `N % BN`, `K % (BK*split)`, `(K/split) % 64` and `BN % (8*WN)` all zero | `_MMA_CANDIDATES[8]` for M <= 8, `[16]` above |
| `nax` | 2 to 32, where `nax_kernel.available()` | `nax_kernel.supported(M, K, N, cfg)`: the tile variant needs a 32-wide side per simdgroup (`tile_matmad_nax` computes nothing for one 16 x 16 fragment by one); the register variant N % (SN·WN), K % (16·TK·SPLIT), at most 32 KB of threadgroup memory and 1,024 threads | `nax_kernel.CANDIDATES`: 8 tile and 13 register configurations |

At M <= 2, `v3` is not a candidate: it wins in isolation there but loses about 1% inside the model (`kernels._tune_shape`).

The tuning procedure (`kernels._tune_shape`):

1. **Correctness.** Every candidate runs on a random input (fixed key `M * 131 + K`, not the global random state). Its output must be within `0.05 * (1 + max|ref|)` of MLX's. A NaN or an exception removes the candidate.
2. **Timing.** (Flint's layers; every other model's are timed as before: each candidate called on every copy in turn, independently, best of 4 interleaved rounds.) Candidates are timed on `max(1, min(16, (64 << 20) // nbytes))` copies of the weights. The aim (code comment) is that the weights come from DRAM as inside a model, not from the GPU's system cache. In fact the copies total at most about 64 MB, unless a single copy is already larger, and well below that for layers under 4 MB, where the 16-copy cap applies. The calls form a chain: each call's input waits on the last call's output (an add of a zero slice of it), as a model's layers wait on each other, `max(16, 2 * ncopy)` calls, the graph built before the clock starts (`_chain_us`); the chain's own adds, timed alone, are taken off. Calls timed back to back without waiting overlapped one's start with another's end, which rewarded few large threadgroups: at 8 rows of Flint's q/k/v projection, `fragq` with 4 tiles a simdgroup was then the fastest and 14% slower than with 1 inside the model, and choices made that way made Flint's 8-row step 2% slower where those made from chains made it 5% faster. Four interleaved rounds run, and each candidate keeps its best round.
3. **Decision.** A non-MLX kernel must be at least 10% faster than MLX: for Flint's layers over the whole chain, its adds included (`< 0.9 *` MLX's time), as a small shape's own time is not much more than noise; for every other model's, over its own time, as before. Otherwise the choice is `("mlx",)`.
4. **Storage.** The choice is stored under the shape key. The best candidate of each family is also stored under `"{key}|{family}"` for the whole-step tuner. The cache file is rewritten.

### Whole-step tuning (`model_tune`, full mode only)

Per-shape timings in isolation miss interactions inside a model, such as cache reuse across layers and overlap of consecutive kernels. For example, at M = 4 `v3` loses to `fragh` on every shape alone, yet it makes the Qwen3.5-2B decode step about 4% faster (`kernels.model_tune`).

For each M from 2 to 32, `model_tune` gathers several options: the per-shape mix, plus each family whose per-shape winner exists for every shape of the model. It times a real batch-M decode step with each option, after a 64-token prefill per row, for 16 steps per round over 5 rounds, and takes the median. A family overrides the per-shape mix only if it is at least 2% faster (`< 0.98 *`) (`kernels.py`).

Timing is pipelined, as the engines decode: step s+1 is built and queued while step s runs. Synchronous timing ranks families differently. On the 0.8B model at M = 8 in fp16, synchronous timing picked `fragh`, which was 17% slower pipelined than `frag` (`kernels.model_tune`). Finished row counts are recorded under `"__model_tuned_pipe__" + md5(shapes)[:10]` so they are not repeated (`kernels.model_tune`, `kernels.model_tune`).

### Tuning modes (`tune_model`)

| Mode | What runs | Where it is the default |
|---|---|---|
| `auto` | If the cache or preset covers every shape for 1 to 16 rows (`tune_pending(max_m=16) == 0`), only `warmup`. Otherwise the `quick` procedure | `Runtime`, `locals.lm` |
| `background` | Serve at once. Untuned shapes run on MLX's kernel, and the server tunes them while idle. Shapes tuned already (for example from a preset) are compiled at load | The server engine (`service.BatchService._run_locals`) |
| `quick` | `pretune(max_m=16)`: every shape for 1 to 16 rows, then `gdn_model_tune`, then `warmup` | `locals tune --mode quick` |
| `full` | `pretune()` up to 32 rows, then `gdn_model_tune`, then `model_tune`, then `warmup` | `locals tune` (`app.cmd_tune`) |
| `off` | Nothing ahead of time. Untuned shapes are tuned on first use | none |

Sources: `kernels.tune_model`. Any other value raises `ValueError`. The log line at `kernels.tune_model` gives quick tuning on an M2 Pro as 2 minutes for Qwen3.5-4B and 7 for Gemma 4 E4B. The full procedure takes 10-20 minutes and gives the best batched throughput (`runtime.Runtime`).

Two consequences for row counts above 16:

- In `auto` mode, a shape with 17 to 32 rows that is not cached gets tuned the first time it occurs, because deferral is off (`kernels.tune_model`, `kernels._choose`).
- In `background` mode those row counts stay on MLX's kernels (`kernels.tune_model`). `pending_work` defaults to `max_m=16`.

`warmup(model, ms)` compiles and runs the chosen kernel of every shape for M in `ms` at load. `tune_model` calls it with 1 to 16 after every mode except `off`, which returns before any warmup. The function's own default is `ms=range(1, 9)`., because each new kernel instance costs about 50 ms of Metal compilation. A kernel that fails to compile or run falls back to `("mlx",)`, which covers a cached choice that the installed mlx no longer compiles (`kernels.warmup`).

### Background tuning while idle

When `tune_model` returns with `_DEFER` set, the service builds `kernels.pending_work(rt.model)`: the untuned (layer, rows) pairs, smallest batches first (`service.BatchService._run_locals`, `kernels.pending_work`). When the request queue is empty (and the other engine, if loaded, has nothing in flight or queued, and no other process marks the GPU busy), `_take` calls `_tune_while_idle`, which tunes one pair with `tune_one` in the engine's own thread, so the GPU is not shared. A request that arrives meanwhile waits for at most that one shape (`service.BatchService`). Another Locals server on the same Mac counts too: each process with a request in flight or queued, or a shape being timed, touches its own file in the user's temporary folder (`locals-gpu/busy-<pid>`) once a second (a thread started by `service._start_heartbeat`, `kernels.mark_busy`), and an idle tuner leaves its shapes while another live process marked itself in the last 3 seconds (`kernels.others_busy`), looking again a second later. A lock in that folder (`tuning.lock`) lets one process time a shape at a time. (A tuner saw only its own engines, and timed kernels next to another server's work, keeping the skewed timings.) `tune_one` sets `_TUNING` so that `_choose` really tunes instead of deferring (`kernels.py`). From then on the shape runs on its tuned kernel. When the list is empty, the server logs that tuning is finished. While a shape is timed (`_tune_shape`), a marker file next to the cache names it (`<cache>.tuning-<pid>`). A Metal error MLX raises in a command buffer's completion handler aborts the process, which no `except` catches, so the shape would be tuned again, and abort the server again, at every start. `_load_tune` reads markers left by dead processes (`_crashed_shapes`): each counts in `__crashed__`, and a shape that stopped a process twice keeps MLX's kernel. One death (a kill, a power cut) only tunes the shape again. SIGTERM (`locals stop`, a model switch, a restart) is not a death of this kind: the server's handler (`server._on_sigterm`) removes its marker and stops new ones (`kernels.stop_timing`), then lets the signal end the process at once, as before. (Two stops during idle tuning used to pin a shape to MLX's kernel, with a message about crashes.) `_load_tune` also removes `.tune-*.json` temporary files older than 10 minutes, which a save cut short by a kill leaves (`_drop_old_temps`).

### Cache file and presets

- **File name:** `tune_v6_<architecture>.json`, where the architecture is `mx.device_info()["architecture"]`. Results are therefore per GPU architecture (`kernels.py`).
- **Location:** `LOCALS_TUNE_CACHE` if set. It names the file itself, not a directory. Otherwise `~/.cache/locals/<file name>` (`kernels.py`). The path (environment variable and GPU architecture) is fixed when `kernels.py` is imported, so set `LOCALS_TUNE_CACHE` before importing locals. The file itself is read lazily, once per process, by `_load_tune`.
- **Load order** (`_load_tune`, `kernels.py`):
  1. The shipped preset for this architecture is loaded first.
  2. The user's cache is loaded on top and overrides it; a dict-valued key such as `__times__` is merged entry by entry.
  3. A user cache that does not parse is renamed to `.bad`, not silently replaced.
  4. If there is no readable user cache (none, or one just renamed to `.bad`) and the preset is non-empty, a user cache is written. Every write leaves out what the preset says (`_beyond_preset`), so the user's file holds only what this Mac measured or changed (a crash pin, for example). A copy of the preset in it overrode later presets: a release that corrected an entry never reached anyone who had run Locals once. (Files written before this keep their copies.)
- **Writes** (`_save_tune`) merge with the file as it is on disk, under an `fcntl` lock on `<cache>.lock` (another process's results are kept), then replace the whole file atomically, via a temporary file flushed to disk and `os.replace`. Writes and tuning both take `_TUNE_LOCK`, an `RLock`, because the server runs two engines (`kernels.py`, `kernels.py`).
- **Format:** a JSON object. Shape keys (`"2560x10240x4"`, `"…x4xbfloat16"`) map to choice lists such as `["frag", 2, 2, 1]`. `"…xP"` keys hold the prompt-reading choice (`["dense"]` or `["mlx"]`). `"__times__"` holds what tuning measured, per shape key and family in microseconds, which `locals tune --report` (`tune_report`) sums per batch size. `"…|family"` keys hold per-family winners. `"__model_tuned_pipe__…"` keys hold lists of finished row counts. `"__mlx__"` is the MLX version the file's timings were taken with. When a load finds another one, the shapes this Mac timed (matmul shapes and how prompts are read) are listed in `"__stale__"` (`_mark_stale`, with a log line): they keep their choice, and the idle tuner (`pending_work`, `tune_one`) and `locals tune` (`pretune`) time them again, each leaving the list once timed (`_unstale`; a merge keeps only what both files still list). Choices timed under an older MLX used to stay for good. A file from before this gets the version and nothing stale. A shape whose timings have no `fragq` (timed before the family existed, where it applies) counts as stale the same way without being listed (`_missing_family`): it keeps its choice until a tuner times it again, and then it has. Keys that start with `__` are kept as they are, and all others are read as tuples (`kernels._read_tune`).
- **Presets:** `locals/presets/tune_v6_applegpu_g14s.json` (M2 Pro and M2 Max) and `tune_v6_applegpu_g17s.json` (M5 Pro: so far only how prompts are read, measured on one for Qwen3.5-4B and 9B) are shipped. It is packaged through `[tool.setuptools.package-data]` (`pyproject.toml:58-59`). Setting `LOCALS_NO_PRESET=1` hides presets, so a start behaves as on a GPU without one (`kernels._preset_path`).

To re-tune from scratch, stop every Locals server, delete the cache file (or point `LOCALS_TUNE_CACHE` at a new path) and set `LOCALS_NO_PRESET=1`. A server left running writes its copy of the cache back at its next save.

## Output-layer helpers (`kernels.py`)

| Function | Purpose |
|---|---|
| `text_model(model)` | The decoder inside a multimodal wrapper (`language_model`), or the model itself (`kernels.text_model`) |
| `tied_embeddings(lm)`, `head_module(lm)` | Whether the vocabulary projection is the embedding table: the flag may be on the instance (Gemma 3), in `args` (Llama, Qwen), or `lm_head` may be missing. Returns the module that projects (`kernels.tied_embeddings`) |
| `post_logits(lm, out)` | Reproduces what the model's forward does after the projection: soft-capping (Gemma 2, 3n, 4), Cohere's `logit_scale`, Granite's `logits_scaling`. These are monotonic, so greedy and constrained choices never depend on them (`kernels.post_logits`) |
| `head_logits`, `forward_last`, `forward_hidden` | `head_logits` projects the hidden states it is given and applies `post_logits`. `forward_last` runs the body and projects only the last position, falling back to the model's own forward when it has no `model` or `args`. `forward_hidden` returns the last position's final normed hidden state (1, 1, D) and does not project (`kernels.py`, `kernels.py`, `kernels.py`) |
| `head_check(model, log)` | Compares the model's own forward against body + `head_logits` on a 6-token probe. A difference above `0.02 * max|ref| + 0.05` is logged; the function returns the max difference, or NaN on an exception. Nothing in `locals/`, `tests/` or `bench/` calls it (`kernels.head_check`) |
| `head_rows(model, h, ids)` | Exact logits for only the vocabulary rows `ids`. A constrained step often allows a handful of tokens, and gathering those rows of the 4-bit head skips most of its weight traffic. It uses the layer's own quantization mode, so an mxfp4 head works too (`kernels.head_rows`); the engine calls it for sparse steps (`engine.Engine._generate_pipelined.head`) |

## Model names and checks before download (`defaults.py`)

`MODELS` holds the short names Locals is tested with (`defaults.py`). Any mlx-lm chat model id or local path also works.

| Short name | Repository |
|---|---|
| `qwen3.5-4b` | `mlx-community/Qwen3.5-4B-MLX-4bit` |
| `qwen3.5-2b` | `mlx-community/Qwen3.5-2B-MLX-4bit` |
| `gemma-4-e4b` | `mlx-community/gemma-4-e4b-it-4bit` |
| `lfm2.5-2.6b` | `LiquidAI/LFM2.5-2.6B-MLX-4bit` (1.6 GB: 8 GB Macs) |
| `minicpm5-2b` | `mlx-community/MiniCPM5-2B-mlx-4Bit` (1.4 GB) |
| `lfm3-1.7b` | `LiquidAI/LFM3-1.7B-MLX-4bit` (1.0 GB; its code ships with Locals, `locals/models/lfm3.py`) |

`ALIASES` maps more names onto these: `qwen` and `qwen3.5` to the 4B; `gemma`, `gemma4`, `gemma-4`, `gemma4-e4b` and `gemma-4-e4b-it` to Gemma 4 E4B; `lfm` and `lfm2.5`; `lfm3`; `minicpm` and `minicpm5` (`defaults.py`).

- **`default_model()`** reads the Mac's memory with `sysctl -n hw.memsize`. It picks `qwen3.5-2b` when memory is known and below 12 GB, and `qwen3.5-4b` otherwise, including when memory is unknown (`defaults.memory_gb`, `defaults.default_model`). The 4B (3 GB of weights, 64k context) and its prompt cache do not fit next to macOS in 8 GB. `DEFAULT_MODEL` is computed once, at import (`defaults.py`).
- **`model_id(name)`** resolves a `--model` value; every command uses it as the argparse `type` (for example `server.main`). Resolution order (`defaults.model_id`):
  1. A short name or alias, matched case-insensitively, becomes its repository; so does an Ollama name of one (`qwen3.5:4b`, `gemma4:e4b`: `:` becomes `-`, and `:latest` is dropped). A short name wins over a folder of the same name in the current directory.
  2. An existing path becomes its absolute path, because the background server runs elsewhere and later commands may run from other folders. Symlinks are kept.
  3. Anything else is returned unchanged.
- **`short_name(model)`** gives the model's name in the API (`locals/<short name>`). It takes the last path component, strips a trailing `-4bit` or `-mlx-4bit` in any capitalization, and lowercases the rest: `MiniCPM5-2B-mlx-4Bit` becomes `minicpm5-2b` (`defaults.short_name`). It is used by the server (`server.Server.__init__`).
- **`too_big(model, remote=False)`** returns a reason the model cannot run, or `None` (`defaults.too_big`).
  - It fails when weights + `HEADROOM_GB` (2.0) exceed `gpu_limit_gb()`, which is MLX's `max_recommended_working_set_size`.
  - The headroom covers the KV cache of a few agents' prompts, the prefill, and the server's margins. Without it, macOS swaps, or Metal stops the process; on a 16 GB Mac that can be a GPU driver panic that takes the whole machine down (`defaults.py`).
  - `weights_gb` sums the top-level `*.safetensors` files of a local folder or of the Hugging Face cache, without network access. With `remote=True` it falls back to the file sizes Hugging Face lists (`defaults.py`).
  - An unknown size or limit passes the check. `LOCALS_IGNORE_MEMORY=1` skips it.
- **`gguf_hint(model, remote=True)`** detects a GGUF model: a `.gguf` file, or a folder or Hugging Face repo with `.gguf` weights and no safetensors. Locals runs MLX models only, and mlx-lm loads no GGUF (`defaults.gguf_hint`).
  - A repo already in the cache with safetensors is accepted without contacting Hugging Face, so startup works offline.
  - For a hint, it strips `gguf` and quantization suffixes (`Q4_K_M`, `IQ…`, `F16`, `BF16`, `F32`) from the name. It searches Hugging Face for MLX builds (`filter="mlx"`, sorted by downloads, at most 3) under that name, and under the part after the first `_` (bartowski's `Qwen_Qwen3.5-0.8B` naming).
  - If nothing is found, it suggests mlx-community or `mlx_lm.convert --hf-path ORIGINAL -q`.
- **Where the checks run:** `locals serve` (in `server.main`) calls `gguf_hint(...) or too_big(..., remote=True)` before downloading anything; the app's `check_model` (through `fetch_model`) calls `gguf_hint(...) or ollama_hint(...) or too_big(..., remote=True)` and also refuses a name that is neither a folder nor a Hugging Face repository, a gated repository and a typo; and exit with the message if either returns one (`server.main`, `app.fetch_model`).
- **`build_id()`** fingerprints the installed code: a SHA-1 of the names, sizes and modification times of `locals/*.py`, except the client-only `plan.py` and `solve.py`, truncated to 12 hex digits (`defaults.build_id`). The app compares it with a running server's to detect a server started before an upgrade (`app._ensure_server`).

## Environment variables

| Variable | Default | Effect |
|---|---|---|
| `LOCALS_TUNE` | `auto` (library), `background` (server) | Tuning mode when none is passed (`runtime.Runtime.__init__`, `lm.patch`, `service.BatchService._run_locals`) |
| `LOCALS_TUNE_CACHE` | `~/.cache/locals/tune_v6_<arch>.json` | Path of the tuning cache file (`kernels.py`) |
| `LOCALS_NO_PRESET` | unset | Any non-empty value hides the shipped presets (`kernels._preset_path`) |
| `LOCALS_MAX_COMPILED` | `16` | Most compiled constraints kept (`runtime.Runtime.__init__`) |
| `LOCALS_COMPILED_GB` | `1.5` | GB of constraint tables kept (`runtime.Runtime._cput`) |
| `LOCALS_IGNORE_MEMORY` | unset | Skip the `too_big` memory check (`defaults.py`) |
| `LOCALS_DTYPE` | `auto` | The compute dtype `Runtime` uses when `dtype="auto"`: `float16` or `bfloat16` forces one (to measure a new GPU; `auto` picks float16 only on GPUs without native bfloat16) |
| `LOCALS_FUSE` | `1` | `0`: no fused projections |
| `LOCALS_KERNELS` | `1` | `0`: MLX's matmul kernels for few rows (no tuned kernels) |
| `LOCALS_GDN_KERNEL` | `1` | `0`: mlx-lm's Gated DeltaNet decode instead of `gdn_kernel.py` (`fuse.USE_GDN_KERNEL`) |
| `LOCALS_DENSE_PREFILL` | timed | `1`: prompts always through dequantize + dense GEMM; `0`: through MLX's quantized GEMM |
| `LOCALS_PAD_ROWS` | `1` | `0`: never compute a batch at more rows. By default batches of 8 to 16 are computed at a larger size, up to twice the rows, where the tuned timings show it at least 7% faster (`_pad_rows`; on an M5 Pro 12 requests computed as 16 ran 10-20% faster). `all`: other sizes too (the timings also pad 2 rows to 3, 4 to 5 and 24 to 32 on some M5 layers; measured end to end, within noise) |
| `LOCALS_EXPERT_KERNELS` | `1` | `0`: Flint's routed experts through `FusedSwitchGLU` (gather_qmm) at every row count (`moe.USE_EXPERT_KERNELS`) |
| `LOCALS_QK_KERNEL` | `1` | `0`: Flint's q/k norms and RoPE as four MLX kernels (`qk_kernel.USE_QK_KERNEL`) |
| `LOCALS_TEXT_CHECKPOINTS` | `1` | `0`: Inkling 2's text prompts (`/v1/completions`) keep no prefixes and are read whole each time (`Server._text_checkpoints`) |
| `LOCALS_KV_BITS` | `16` (Inkling 2: `8`) | `8`: Flint's full-attention keys and values in 8 bits (`qkv.py`): about twice the context, 4 to 13% slower writing. Inkling 2 has them in 8 bits unless `16` |
| `LOCALS_GDN_FAST` | timed | `1`: unpadded prompts through MLX's `mx.fast.gated_delta_update` in Qwen3.5's recurrent layers; `0`: through mlx-lm's kernel (`kernels.gdn_fast`) |
| `LOCALS_MUSE_KERNELS` | `1` | `0`: Muse Glimmer's layers through MLX's kernel at every number of rows (`muse_fast.MuseLinear`) |
| `LOCALS_ZAYA_DRAFT` | `1` | `0`: ZAYA a token a step, without its own drafts (`zaya_fast.bind_draft`) |
| `LOCALS_ZAYA_CANVAS_REUSE` | `1` | `0`: a new canvas every pass that drafts, as the release's servers run it |
| `LOCALS_ZAYA_KERNELS` | `1` | `0`: ZAYA's passes through its plain modules |
| `LOCALS_QWEN4_DRAFT` | `1` | `0`: Qwen4 without its drafting head (`qwen4_fast.bind_draft`) |
| `LOCALS_QWEN4_DRAFT_MIN_P` | `0.6` | A round of Qwen4's drafts stops at the draft that takes the head's probability of them together to this or less |
| `LOCALS_QWEN4_DRAFT_DEPTH` | `2` | Most tokens Qwen4's head drafts a round |
| `LOCALS_QWEN4_SHARED_SLOT` | `0` | `1`: a block's shared expert is a slot of its routed experts' kernels, where it is quantized as they are |
| `LOCALS_QWEN4_COMPILE` | `1` | `0`: Qwen4's layers build a few rows' step in Python each time, not replayed by MLX |
| `LOCALS_QWEN4_CALIBRATE` | (auto) | `0`: keep the M4 Pro's constants on any GPU; `1`: measure them when the model loads, on any GPU |
| `LOCALS_QWEN4_NGRAM_WARM` | (auto) | `1`/`0`: read the n-gram table into the file cache when the model loads, or never (auto: where memory is four times the table) |

## Code switches

| Constant | Value | Where |
|---|---|---|
| `USE_GDN_KERNEL` | `True` unless `LOCALS_GDN_KERNEL=0` | `fuse.py` |
| `_GDN_MAX_S` | `4`; the 16-token limit with `want_states` is a literal in the condition at `fuse.FusedGatedDeltaNet._mix`. `gdn_kernel.MAX_S = 16` (`gdn_kernel.py`) is defined but never referenced | `fuse.py`, `fuse.FusedGatedDeltaNet._mix` |
| `USE_ADD_RMS` | `False` | `fuse.py` |
| `USE_RAGGED` | `False` | `packed.py` |
| `MIN_M`, `MAX_M` | `1`, `32` | `kernels.py` |
| `MIN_M_SMALL`, `MAX_M_SMALL` | `3`, `6` | `kernels.py` |
| `PREFILL_M` | `128` | `kernels.py` |
| `DENSE_MAX` | `1 << 27` | `kernels.py` |

## Things to keep in mind when changing this code

- Never draw from MLX's global random state during load or tuning. Seeded sampling must match mlx-lm's. That is why `_concat_quantized` avoids the constructor, and why the probes use fixed keys (`fuse.py`, `fuse._swiglu_mlp`, `kernels._tune_shape`).
- `enable_small_m` matches exact types only. A subclass of `QuantizedLinear` may compute differently and is left alone (`kernels.py`).
- Tuning keys carry the activation dtype. Different GPU architectures already use separate cache files (`kernels.py`). The dtype in the key separates a bf16 model from an fp16 model on the same GPU, for example Gemma 3 (kept in bf16) next to Qwen3.5 (fp16) on an M2. `fragh` must never run on bf16 activations. (`kernels._choose`, `kernels._choose`).
- A new kernel family needs four things: a branch in `_launcher`, candidate rules in `_time_shape`, an entry in `model_tune`'s `families` if it should compete there, and correctness under the tolerance check. A new choice can also break a cached file on another mlx version; `warmup` falls back to MLX in that case.
