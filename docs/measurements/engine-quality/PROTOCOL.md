# Speed and quality of Mac inference engines: the method, fixed before measuring

Written 16 December 2026, before any engine was compared. Only a smoke test of the pipeline had run (Locals with
ZAYA, to find bugs in the scripts; it found one: a text prompt that began with the start token was given it twice).
Changes after this point are listed at the end with their reason.

## Machine and rules

MacBook Pro, M4 Pro, 24 GB, macOS 15.7.7, GPU memory limit 20,480 MB, MLX 0.32.4, mlx-lm 0.32.2. One model and one
server at a time; memory checked before each run; a run is stopped under 8% free memory. Locals is upstream main
(`0c86f15`), in a clean checkout.

## Models

1. **Inkling 2 Mini** (not Base) and 2. **Qwen4-35B-A3B**: asked for by name.
2. A third, small one that most engines load: **Qwen3.5-4B** (needs a download). **ZAYA1.5-8B-Diffusion** is measured
   too because it is on disk, but only Locals runs its diffusion decoding, so it compares few engines.

An engine that cannot load a model on this Mac gets a row saying so, with the reason.

## Engines and their configuration

Each engine runs the build and the settings its own documentation recommends for speed on a 24 GB Mac; the exact
command is recorded with the result. Where two engines can load the same weight files, that pair is also reported
(same weights, so any difference is the engine's arithmetic and decoding, not the build).

- Locals: `python -m locals.server --temp 0`, its own build of each model, defaults (drafting on); `--slots 4` for
  the 16 to 18 GB models, as its documentation says for 24 GB.
- Stock MLX: mlx-lm's generator on the same build behind Locals' server (`--engines mlx`); for Qwen3.5-4B also
  mlx-lm's own server with its defaults.
- Others (llama.cpp, Ollama, oMLX, LM Studio, ...): installed and run only after each install and
  download.

## Quality (the y axis)

**Primary: fidelity to the release.** Set F: 24 fixed prompts (6 prose, 6 code, 6 JSON, 6 reasoning), thinking off,
temperature 0, replies of natural length up to 192 tokens. The prompt is rendered once with the model's own chat
template and sent to every engine's text-completion endpoint, so every engine reads the same tokens (the client
checks the server's prompt token count). Each reply is then scored by the **reference: the model's release at the
precision it was published in, computed in MLX with float32 activations, teacher forcing**. Two numbers:

- **first-choice share**: the share of the reply's tokens that are the reference's own first choice given the same
  text before them (a greedy decoder computing the reference exactly scores 100%); with a 95% interval from
  resampling the 24 replies. **This is the y axis of the charts.**
- mean log-probability of the reply's tokens under the reference.

It needs nothing from the server but the text, so it is the same measurement for every engine. A reference larger
than this Mac's memory is computed a layer at a time from the SSD (the same arithmetic, slower). Check of the
scorer: a build's replies scored by the same build must come out near 100%.

**Secondary: answers that can be checked.** Set T: 120 generated items with computed integer answers (40 word
problems, 40 Python traces, 40 small reasoning items), seed 20261216, through the chat endpoint (the engine's own
template handling), thinking off, temperature 0, 400 tokens, 4 at once; the last `Answer: N` is checked. With 120
items the 95% interval is about +/- 8 points: it catches a broken engine or build, not small differences.

## Speed (the x axis)

Set S through the chat endpoint, streamed, temperature 0: essay prompts that run to the 256-token limit, each with a
nonce so no prompt cache helps; 1 and 4 requests at once (8 too for models under 8 GB); two rounds after a warm-up,
the median. Tokens are counted by the client with the model's tokenizer, on the client's clock.

- **x axis: tokens per second while writing (first token to last), one request**; a second chart for 4 at once.
- Also reported: end-to-end tokens per second and the time to the first token.

## What is decided now and not after

The metrics, the sets, the token limits, the request counts, which number goes on which axis, and that every
engine's row is reported whatever it shows, including where Locals is slower or lower.

## Known limits (before measuring)

- Qwen4's release (114 GB, bfloat16) is not on this Mac and no build of it fits beside a reference, so its fidelity
  can be scored only if the release is streamed from the hub once (a 114 GB download, decided later: change 10 and the results);
  otherwise Qwen4 has speed and task score only.
- Inkling 2 Mini's release is itself quantised by its maker (experts NVFP4 and MXFP8); "the release" is the
  reference, not an unquantised model.
- 24 prompts of up to 192 tokens (about 4,000 scored tokens an engine) and 120 tasks are small sets.
- The Mac's speed varies from day to day and security software runs in the background; rows are compared within
  one session.

## Changes after writing

1. **Task replies may be 1,024 tokens long, not 400** (16 December, after the first run of set T, Locals with ZAYA,
   and before any other engine ran): 89 of its 120 replies were cut off at 400 tokens while still working through
   the steps, so the set measured verbosity, not answers. The first run's file is kept as `zaya_locals_task400.json`.
   Every engine runs the 1,024-token version.
2. **ZAYA is dropped; the models are Inkling 2 Mini and Qwen4-35B-A3B** (16 December, by request: "zaya is not the
   best model to test against, I would prefer the qwen4 or inkling"). ZAYA had been run on Locals and, in part, on
   stock MLX by then; those numbers are kept as a note, not as a result.
3. **The engines to compare against are a list given on 16 December**: oMLX, DwarfStar 4 (ds4), MTPLX, mlx-serve,
   TensorFold, Swiftlet, Splash and Rapid-MLX, with llama.cpp and stock MLX as baselines.
4. **1 and 2 requests at once, not 1 and 4; tasks 2 at once; the server is stopped under 5% free memory or when
   swap has grown by 1 GB** (16 December, after Inkling 2 Mini on Locals left 6 to 9% free and
   the 8% line stopped its first run after four requests). The second chart is for 2 requests at once.
5. **Inkling 2 Mini's text prompts end with the reply's header** (`<|message_model|><|content_text|>`), which the
   model otherwise writes itself (after a line of thought, even at effort 0): servers drop such marker tokens from
   their text, and the reference needs every token. Decided before any Inkling reply was scored.
6. **The speed set runs before the task set, and every set keeps what it has when a server is stopped** (16
   December, after the memory guard stopped llama.cpp's first try at reply 16 and nothing had been saved).
7. **oMLX and MTPLX are also run with the override their own error message names** (oMLX `--memory-guard
   aggressive`, MTPLX `--allow-swap`), after both refused Inkling 2 Mini under their default guards; the refusal is
   the default-settings result and the override rows are labelled (16 December).
8. **Other model jobs ran on the Mac during the benchmark** and both were kept
   running: a log records them from 07:55 on (before that, from their file times: 07:08,
   07:24-07:25, 07:39-07:41, 07:43-07:49); a speed set that overlapped a job is repeated.
9. **The x axis is end-to-end tokens per second by the server's token count on the client's clock** (256-token
   replies; sending to the end of the stream), not the client's count between first and last token: MTPLX does not
   stream the model's line of thought, so the client saw 42 to 62 of each reply's 256 tokens. The limit of 256 is
   checked by the finish reason. Every engine is moved the same way (the prompt's reading is now inside the time).
10. **Qwen4's quality axis is the task score**: its release is not on this Mac, so no reply could be scored
   against it. Locals' and stock MLX's replies were also scored by the same build computed in float32, which
   measures the engines' arithmetic on those weights and says nothing about another engine's build.
11. **Qwen4 on Locals is reported with its drafting head off** (`LOCALS_QWEN4_DRAFT=0`, 0.5 GB less): with its
   defaults the memory rule stopped it twice. Qwen4's tasks were asked with thinking off by a request field
   (Locals' server lets this model think by default; oMLX and llama.cpp do the same).
12. **TensorFold's own Inkling pack was downloaded after its engine failed on the two builds on disk** (16.8 GB,
   the size stated before the download); **oMLX's first "aggressive" test was void** (an earlier server process of
   its own was still answering) and was repeated.
13. **The swap line counts only while free memory is under 10%** (16 December, evening): a run
   is stopped under 5% free memory, or when swap has grown 1 GB since its start *and* free memory is under 10%.
   Before this the swap line alone had stopped TensorFold on Qwen4 at 31% free (its model had been unloaded while
   idle, and reloading it moved other apps to swap). llama.cpp's Qwen4 runs, stopped at 7 to 8% free with swap
   still growing, would be stopped under the new wording too and stand as they are.
14. **Engines added for Qwen4 in the evening**: Magnitude, TensorFold, Strata, ds4, and MTPLX
   and Rapid-MLX on a build adapted for them. Magnitude has no text endpoint, so its fidelity replies came
   through its chat endpoint (its prompt token counts matched the template's on all 24 prompts), and it ignores
   temperature 0 (two identical requests gave different replies), so its replies are sampled.
15. **Three sets added on 18 December** (longer contexts, more extensive tests, Locals on its
   updated builds only): set L (questions about generated documents of 2,000 to 16,000 tokens for Inkling 2 Mini
   and 1,000 to 3,000 for Qwen4, which has no room for more on this Mac), set C (32 tool calls). Only the engines
   whose builds were still on disk ran them. Decided after the first tries and before any row was kept: the
   document is the system message, and an answer may be 256 tokens long.
16. **The charts are quadrant charts** (18 December): a logo a point, no interval bars, the
   plane cut at the median engine on the chart. The intervals stay in the tables.
