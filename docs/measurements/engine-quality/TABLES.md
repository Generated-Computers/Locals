## Inkling 2 Mini

| Engine | Build | Tokens that are the release's first choice (95% interval) | Mean log-prob | Tasks right, of 120 (95% interval) | Tokens/s, 1 request | Tokens/s, 2 requests at once | Tokens/s on the fidelity replies (replies) | First token |
|---|---|---|---|---|---|---|---|---|
| Locals | its own: experts NVFP4 as released, attention and head 8-bit (15.6 GB) | **98.9%** (98.4% to 99.3%) | -0.156 | **118** (94% to 100%); 2 cut off at 1,024 tokens | **32.8** | **50.3** | 49.0 (24) | 0.48 s |
| Stock MLX (same weights) | the same files as Locals | **98.7%** (98.2% to 99.2%) | -0.153 | **120** (97% to 100%) | **16.9** | **30.3** | 17.0 (24) | 0.55 s |
| MTPLX 3.1.0 (--allow-swap) | Youssofal/Inkling-2-Mini-MTPLX-Bare-Speed (16.0 GB) | **97.4%** (96.3% to 98.4%) | -0.140 | **120** (97% to 100%) | **43.2** | **41.4** | 59.5 (24) | 0.56 s |
| llama.cpp b12977 | Inkling-2-Mini-AD-Q4_K.gguf (16.5 GB, imatrix Q4_K) | **98.3%** (97.8% to 98.8%) | -0.155 | not finished (1 of the first 2) | **17.9** | **22.9** | 16.4 (24) | 0.58 s |
| oMLX 0.8.5 (--memory-guard aggressive) | mlx-community/Inkling-2-Mini-oQ4e-mtp (16.9 GB) | **99.1%** (98.6% to 99.5%) | -0.152 | not finished (11 of the first 30) | **41.5** | none | 41.6 (24, end to end) | 3.91 s |

Engines that could not run it on this Mac:

- **TensorFold 1.4.4**: could not load any Inkling 2 Mini build tried: Locals' build ('bits must be 4 for Inkling 2 Mini MLX affine4'), oMLX's oQ4e-mtp ('MissingTensor') and TensorFold/Inkling-2-Mini-TFQ-4.00, the pack its own model card marks for a 24 GB Mac ('checkpoint has no tensor ... w13_weight'; 1.4.4 lists formats tfq3 and tfq5, the pack is TFP6); the checkpoint its documentation serves (NVFP4, 20.8 GiB) is 'more than the GPU may hold' by its own catalog.
- **Splash 1.8.2**: needs macOS 26.4 or later (this Mac: 15.7.7).
- **mlx-serve 26.12.4**: needs macOS 26.2 or later.
- **Rapid-MLX 1.1.9**: its Inkling entry is a modified model (extra looping) that asks for 32 GB.
- **DwarfStar 4 (ds4)**: does not support Inkling (DeepSeek V4, GLM 5, Qwen3.8-Flash-Next and Qwen4 only).
- **Swiftlet 0.1.0**: runs only its own packs of Qwen3.6-35B-A3B and Qwen3-Next-80B.

How each was run:

- **Locals**: `python -m locals.server --model ~/models/Inkling-2-Mini-MLX-nvfp4 --slots 4 --temp 0 (upstream main 0c86f15, defaults: draft model on)`.
- **Stock MLX (same weights)**: `python -m locals.server --engines mlx --preload mlx (mlx-lm 0.32.2's generator on the plain model code; mlx-lm itself has no Inkling 2 support yet)`.
- **MTPLX 3.1.0 (--allow-swap)**: `mtplx serve --model PACK --reasoning off --allow-swap`. Note: with its default guard every request was refused (HTTP 507, 'the other apps on this Mac leave 2.1 GiB free'); --allow-swap is the override its message names; MTP drafting on, its default.
- **llama.cpp b12977**: `llama-server -m GGUF -ngl 99 -fa on -np 2 -c 16384`. Note: Homebrew's build; no drafting (its dspark draft file was not downloaded); the task set was stopped by the memory rule at item 2 (swap had grown 1.1 GB).
- **oMLX 0.8.5 (--memory-guard aggressive)**: `omlx-cli serve --model-dir DIR --memory-guard aggressive, Lightning MTP enabled for the model (model_settings.json: mtp_enabled)`. Note: with its default guard it refused to load the build (HTTP 507, 'Model (17.16GB) does not fit under the dynamic memory ceiling (14.49GB)'); 'aggressive' is the tier its message names. Even so its prefill guard rejected prompts at times: with 2 requests at once one got no reply, and 19 of the first 30 task replies were cut off without an end, so neither is reported; its text endpoint sends a reply in one piece, so the fidelity replies' rate is whole replies over their whole time.

## Qwen4-35B-A3B

| Engine | Build | Tokens that are the release's first choice (95% interval) | Mean log-prob | Same build in float32: first choice | Tasks right, of 120 (95% interval) | Tokens/s, 1 request | Tokens/s, 2 requests at once | Tokens/s on the fidelity replies (replies) | First token |
|---|---|---|---|---|---|---|---|---|---|
| Locals, re-quantized build (drafting head off) | the same tensors, bits and size as its build, rounded against calibration text (GPTQ; build/requant_qwen4.py), 17 December | **93.4%** (91.3% to 95.2%) | -0.186 | other weights | **115** (91% to 98%); 4 cut off at 1,024 tokens | **68.0** | **103.6** | 72.1 (24) | 0.21 s |
| Locals (drafting head off) | its own: experts 3-bit, the rest 4 and 8-bit (17.1 GB in memory, table of 20.5 GB on the SSD) | **91.3%** (89.4% to 93.3%) | -0.250 | 97.0% (96.1% to 97.9%) | **110** (85% to 95%); 8 cut off at 1,024 tokens | **68.1** | **105.7** | 72.8 (24) | 0.21 s |
| Locals (defaults) | the same, with its 0.5 GB drafting head (17.5 GB in memory) | **91.5%** (89.0% to 93.8%) | -0.269 | 96.4% (95.1% to 97.5%) | not finished (7 of the first 8) | **61.4** | **97.2** | 76.7 (21) | 0.28 s |
| Stock MLX (same weights) | the same files as Locals | **92.3%** (89.9% to 94.4%) | -0.244 | 97.1% (96.0% to 98.0%) | not finished (90 of the first 100) | **30.3** | **54.9** | 32.1 (24) | 0.33 s |
| oMLX 0.8.5 (--memory-guard aggressive) | mlx-community/Qwen4-35B-A3B-oQ2.5e-mtp: half of the weights 2-bit (14.7 GB in memory, 27.8 GB on disk) | **90.0%** (87.4% to 92.5%) | -0.326 | other weights | **105** (80% to 92%); 8 cut off at 1,024 tokens | **55.7** | **74.9** | 74.3 (24) | 0.37 s |
| Magnitude 0.3.34 (samples) | unsloth/Qwen4-35B-A3B-GGUF UD-IQ2_M (15.1 GB + 11.5 GB table) | **94.0%** (92.2% to 95.6%) | -0.177 | other weights | **115** (91% to 98%); 5 cut off at 1,024 tokens | **40.7** | **56.3** | 43.6 (24) | 0.64 s |
| Strata 0.1.83 | strata-engine/Qwen4-35B-A3B-Strata Compact (11.5 GB + 11.5 GB table + MTP) | **86.7%** (82.3% to 90.7%) | -0.491 | other weights | **106** (81% to 93%); 8 cut off at 1,024 tokens | **41.6** | **42.5** | 53.8 (24) | 0.79 s |
| TensorFold 1.4.4 | TensorFold/Qwen4-35B-A3B-TFQ-2.50 (36.0 GB on disk) | **93.7%** (92.0% to 95.6%) | -0.170 | other weights | not run | **12.5** | **12.6** | 13.5 (24) | 1.33 s |
| llama.cpp b12977 | unsloth UD-IQ2_M (15.1 GB + table) with its MTP draft (1.6 GB) | **93.1%** (91.1% to 95.0%) | -0.185 | other weights | not run | none | none | 60.8 (17) | 0.31 s |
| llama.cpp b12977, 3-bit tier | unsloth UD-IQ3_XXS (17.2 GB + table) | **94.0%** (92.2% to 95.7%) | -0.199 | other weights | not run | none | none | 45.4 (10) | 0.24 s |

Engines that could not run it on this Mac:

- **MTPLX 3.1.0**: its own packs need 24 GiB or more resident (published); on Locals' build it refuses ('at least 18.3 GiB resident plus 8 GiB system headroom is required'); on oMLX's 2.5-bit build it keeps the n-gram table in memory ('27.9 GiB resident plus 8 GiB'); its converter (`mtplx forge`) accepts that build but must load it whole to verify it (35 GiB).
- **Rapid-MLX 1.1.9**: its own Qwen4 entry 'needs a Mac with at least 32 GB of unified memory'; on oMLX's 2.5-bit build it refuses at preflight ('needs ~32 GB'), and with the preflight skipped its SSD offload cannot read that build's table ('invalid or duplicate PLE safetensors entry').
- **DwarfStar 4 (ds4)**: built here from source, but not run: its only Qwen4 file is 66.3 GB and the disk had 66 to 69 GB free, which leaves no room for swap; its converter makes Q4 files only, from the 114 GB release. Runnable if 15 GB more disk is freed.
- **Splash 1.8.2, mlx-serve 26.12.4**: need macOS 26.4 and 26.2 (this Mac: 15.7.7).
- **Swiftlet 0.1.0**: runs Qwen3-Next and Qwen3.5/3.6 packs only; no Qwen4 support (its README).

How each was run:

- **Locals, re-quantized build (drafting head off)**: `LOCALS_QWEN4_DRAFT=0 python -m locals.server --model ~/models/Qwen4-35B-A3B-MLX-mixed-3-4bit-cal --slots 4 --temp 0; requests with reasoning_effort none`. Note: made after the comparison, from its result: not one of the builds the engines shipped on 16 December.
- **Locals (drafting head off)**: `LOCALS_QWEN4_DRAFT=0 python -m locals.server --model ~/models/Qwen4-35B-A3B-MLX-mixed-3-4bit --slots 4 --temp 0; requests with reasoning_effort none`. Note: the only Locals configuration that finished all three sets within the memory rule (lowest free memory 5%).
- **Locals (defaults)**: `python -m locals.server --model ~/models/Qwen4-35B-A3B-MLX-mixed-3-4bit --slots 4 --temp 0`. Note: stopped by the memory rule (4% free) after 21 of the 24 fidelity replies, and again after 8 tasks, on three tries; its speed set ran in a separate start, with the model thinking (Locals' default for this model).
- **Stock MLX (same weights)**: `python -m locals.server --engines mlx --preload mlx (mlx-lm 0.32.2's generator on the plain model code); tasks with reasoning_effort none`. Note: its task set was stopped by the memory rule (4% free) after 100 items, 90 of them right; its speed set ran with the model thinking (the server's default for this model).
- **oMLX 0.8.5 (--memory-guard aggressive)**: `omlx-cli serve --model-dir DIR --memory-guard aggressive, Lightning MTP enabled; requests with enable_thinking false`. Note: with its default guard it refused to load ('Model (14.69GB) does not fit under the dynamic memory ceiling (14.39GB)'); its larger builds (oQ3e-mtp 30.9 GB, oQ4e-mtp 35.2 GB) do not fit this Mac.
- **Magnitude 0.3.34 (samples)**: `magnitude serve; models folders add DIR; models context ID 32768; models load ID (drafter: the model's own MTP heads, its preselection); requests with reasoning_effort none`. Note: it ignores temperature 0 (two identical requests gave different replies; its parameter list has no temperature), so its replies are sampled and its fidelity is that of sampled text; no text endpoint, so the fidelity prompts went through chat (prompt token counts matched on all 24); 26% memory free at its lowest.
- **Strata 0.1.83**: `strata launch --model-path Compact.strata --effort off --vision off --context 32k (defaults: int8 cache, MTP drafting)`. Note: its larger Compact-v3 pack (15.3 GB) took free memory from 18% to 2% in two seconds while loading and was killed by the guard; fidelity prompts through chat (no text endpoint; token counts matched).
- **TensorFold 1.4.4**: `tensorfold serve TensorFold/Qwen4-35B-A3B-TFQ-2.50 --no-thinking --parallel 2 (drafts: copies only, its default for this pack)`. Note: task set skipped: at 12.5 tokens/s it would take over an hour.
- **llama.cpp b12977**: `llama-server -m GGUF -ngl 99 -fa on -np 2 -c 16384 --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-model MTP.gguf`. Note: stopped by the memory rule after 17 of 24 fidelity replies (swap had grown 1.1 GB at 8% free); the 3-bit tier (UD-IQ3_XXS, 17.2 GB) was stopped three times, after 0 to 14 replies.
- **llama.cpp b12977, 3-bit tier**: `llama-server -m GGUF -ngl 99 -fa on -np 2 -c 16384`. Note: stopped by the memory rule after 10 replies.
