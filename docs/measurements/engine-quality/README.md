# Speed and quality of Mac inference engines on Inkling 2 Mini and Qwen4-35B-A3B

Part of the [measurements](../README.md) of Locals.

Measured on 16 December 2026 on one MacBook Pro (M4 Pro, 24 GB, macOS 15.7.7, GPU limit 20,480 MB). Locals is
upstream main (`0c86f15`). Every number here was measured on this Mac unless it says "published". The method was
written down before the engines were compared ([PROTOCOL.md](PROTOCOL.md), with the sixteen changes made since and
why); full tables with every command are in [TABLES.md](TABLES.md).

## What came out

**Update, 17 December: Locals' Qwen4 build re-quantized, 91.3% to 93.4% at the same speed and size.** Following
the result below, the build's 3- and 4-bit tensors were rounded again against calibration text (same bits, same
files, same memory; the engine is untouched). On the same benchmark it gives 93.4% fidelity (interval 91.3 to
95.2%), 115 of 120 tasks (110 before) and 68 tokens/s for one request, 104 for two. That puts Locals level with
the best builds on fidelity (Magnitude 94.0%, TensorFold 93.7%, llama.cpp 93.1%; the intervals overlap almost
entirely) at 1.7 times the speed of the nearest of them. It is not the highest point on the chart, and it was
made after seeing the comparison, which the other engines' builds were not. The converter in this repository
still makes the old build; the calibrated rounding is a separate change, not merged here. Details in "Locals' Qwen4 build,
re-quantized" below. The rest of this section is the comparison as measured on 16 December.

**Qwen4-35B-A3B: Locals is the fastest engine, and its build is in the middle on quality.** Seven engines ran
the model on this Mac. Locals writes 68 tokens/s for one request and 106 for two; the next fastest, oMLX, writes
56 and 75. But 91.3% of Locals' tokens are the full-precision release's own first choice, against 93 to 94% for
the three engines that run Unsloth's 2-bit GGUF or TensorFold's 2.5-bit pack (Magnitude, llama.cpp, TensorFold),
90.0% for oMLX's 2.5-bit build and 86.7% for Strata's Compact pack. So nobody is upper right of everyone:
Magnitude is higher and slower (41 tokens/s), Locals is faster and lower. The intervals of Locals (89.4 to 93.3%)
and Magnitude (92.2 to 95.6%) overlap by about a point.

**What that says about Locals.** The engine is fast: on the same weights it is 2.2 times stock MLX, at the same
fidelity (91.3% against 92.3%, inside the noise; 97.0% against 97.1% when scored by the same build in float32).
The weak point is the build: Locals' converter gives the experts plain 3-bit quantisation, and builds made with
calibration data lose less at 2 bits than it does at 3. A better Qwen4 build for Locals would move its point up
without touching its speed (done on 17 December: see the update above).

**Inkling 2 Mini: Locals is not upper right for a single request.** Two engines are faster once their memory
guards are relaxed: oMLX (41 tokens/s, 99.1% fidelity) and MTPLX (43 tokens/s, 97.4%), against Locals' 33
tokens/s at 98.9%. oMLX is faster at equal fidelity. MTPLX is faster and lower: its interval (96.3 to 98.4%) ends
where Locals' begins (98.4 to 99.3%). With two requests at once Locals leads (50 tokens/s; MTPLX 41, oMLX failed).

**Default settings.** Locals, llama.cpp, stock MLX, Magnitude, TensorFold and Strata ran as installed. oMLX
refused both models and MTPLX refused Inkling until a guard was relaxed. With Qwen4, Locals itself fit the
memory rule only with its 0.5 GB drafting head switched off.

**"Speed at the cost of quality" shows up as "fitting at the cost of quality".** Among the 4-bit-class Inkling
builds the spread is 1.7 points. On Qwen4, where a 24 GB Mac forces 2 to 3 bits, the spread is 7 points, and it
follows the quantiser more than the bit count: 2-bit builds are at both the top (93 to 94%) and the bottom (86.7%).

**Engines from the list that could not run on this Mac**: Splash and mlx-serve (need macOS 26); MTPLX and
Rapid-MLX on Qwen4 (no build fits, and adapting oMLX's build for them failed, details below); TensorFold on
Inkling; Swiftlet (no support for either model); ds4 (built, but its 66 GB file leaves the disk no room).

Speed across, quality up, the plane cut at the median engine on the chart; Locals is drawn with its build of 17
December (made after the comparison: see the update above). Intervals are in the tables, not on the charts.

![Qwen4-35B-A3B, one request](charts/quad-qwen4-1.svg)

![Qwen4-35B-A3B, two requests at once](charts/quad-qwen4-2.svg)

![Inkling 2 Mini, one request](charts/quad-inkling-1.svg)

![Inkling 2 Mini, two requests at once](charts/quad-inkling-2.svg)

Dark versions of the charts are beside them (`-dark.svg`).

## Inkling 2 Mini

Quality is fidelity to the release: 24 fixed prompts, replies of up to 192 tokens at temperature 0, each reply
scored by the release itself (computed in MLX with float32 activations, a layer at a time from the SSD): the share
of the reply's tokens that are the release's own first choice. Speed is 256-token replies through the chat
endpoint, end to end.

| Engine | Build | Release's first choice (95% interval) | Tasks right, of 120 | Tokens/s, 1 request | Tokens/s, 2 at once | Default settings |
|---|---|---|---|---|---|---|
| **Locals** | its own, 15.6 GB: experts as released (NVFP4), attention and head 8-bit | **98.9%** (98.4 to 99.3) | 118 | **32.8** | **50.3** | ran |
| Stock MLX, same weights | the same files | 98.7% (98.2 to 99.2) | 120 | 16.9 | 30.3 | ran |
| oMLX 0.8.5 | `mlx-community/Inkling-2-Mini-oQ4e-mtp`, 16.9 GB | **99.1%** (98.6 to 99.5) | not finished | **41.5** | failed | refused to load; ran with `--memory-guard aggressive` |
| MTPLX 3.1.0 | `Youssofal/Inkling-2-Mini-MTPLX-Bare-Speed`, 16.0 GB | 97.4% (96.3 to 98.4) | 120 | **43.2** | 41.4 | refused every request; ran with `--allow-swap` |
| llama.cpp b12977 | `Inkling-2-Mini-AD-Q4_K.gguf`, 16.5 GB | 98.3% (97.8 to 98.8) | stopped at 2 | 17.9 | 22.9 | ran; task set stopped by the memory rule |

- oMLX's build is almost Locals' recipe (experts as released, attention and head 8-bit), so equal fidelity is
  what one would expect; its speed comes from its drafting ("Lightning MTP", enabled for the run as its model card
  says) and kernels. With two requests at once one of them got no reply, and 19 of its first 30 task replies were
  cut off without an end: its prefill guard rejects prompts when memory is this tight.
- MTPLX drafts by default and does not stream the model's line of thought.
- llama.cpp ran without drafting: its draft file for this model was not downloaded.
- The task set does not separate the engines: 118 to 120 of 120.

Could not run Inkling 2 Mini on this Mac:

- **TensorFold 1.4.4**: failed to load all three builds tried, including `TensorFold/Inkling-2-Mini-TFQ-4.00`,
  which its own model card marks for a 24 GB Mac ("checkpoint has no tensor ... w13_weight"). The checkpoint its
  documentation serves is "more than the GPU may hold" by its own catalog.
- **Splash 1.8.2** and **mlx-serve 26.12.4**: need macOS 26.4 and 26.2.
- **Rapid-MLX 1.1.9**: its Inkling entry is a modified model that asks for 32 GB (published).
- **DwarfStar 4 (ds4)**, **Swiftlet 0.1.0**: no Inkling support.

## Qwen4-35B-A3B

Quality is fidelity to the release, as for Inkling. The release (114 GB, bfloat16) fits neither this Mac's memory
nor its disk, so it was streamed from Hugging Face a file at a time and computed a layer at a time over all 192
replies at once (`bench/ref_qwen4.py`; the same code on Locals' own build reproduces the ordinary scorer's
numbers exactly).

| Engine | Build | Release's first choice (95% interval) | Tasks right, of 120 | Tokens/s, 1 request | Tokens/s, 2 at once | Lowest free memory |
|---|---|---|---|---|---|---|
| **Locals**, re-quantized build of 17 December (drafting head off) | the same tensors and bits, rounded against calibration text; 17.1 GB in memory | **93.4%** (91.3 to 95.2) | 115 | **68.0** | **103.6** | 7% |
| **Locals** (drafting head off) | its own: experts 3-bit, the rest 4 and 8-bit; 17.1 GB in memory | 91.3% (89.4 to 93.3) | 110 | **68.1** | **105.7** | 5% |
| Stock MLX, same weights | the same files | 92.3% (89.9 to 94.4) | stopped at 100 (90 right) | 30.3 | 54.9 | 4% |
| oMLX 0.8.5 (`--memory-guard aggressive`) | `mlx-community/Qwen4-35B-A3B-oQ2.5e-mtp`, half the weights 2-bit; 14.7 GB | 90.0% (87.4 to 92.5) | 105 | 55.7 | 74.9 | 11% |
| Magnitude 0.3.34 | `unsloth/Qwen4-35B-A3B-GGUF` UD-IQ2_M, 15.1 GB + table | **94.0%** (92.2 to 95.6) | **115** | 40.7 | 56.3 | 26% |
| Strata 0.1.83 | its Compact pack, 11.5 GB + table | 86.7% (82.3 to 90.7) | 106 | 41.6 | 42.5 | 7% |
| TensorFold 1.4.4 | its TFQ-2.50 pack, 36 GB on disk | 93.7% (92.0 to 95.6) | not run | 12.5 | 12.6 | 11% |
| llama.cpp b12977 | UD-IQ2_M with its MTP draft | 93.1% (91.1 to 95.0), 17 replies | not run | stopped | stopped | 8% |
| Locals, defaults | with its drafting head, 17.5 GB | 91.5% (89.0 to 93.8), 21 replies | stopped at 8 | 61.4 | 97.2 | 4% |

- **Magnitude does not decode greedily**: the same request gives a different reply each time, `temperature: 0` is
  accepted and ignored. Its fidelity is that of sampled text and is still the highest. It streams part of the
  experts from the SSD, which is why it keeps a quarter of the memory free.
- **llama.cpp** was stopped by the memory rule on every try: the 3-bit tier (UD-IQ3_XXS, 17.2 GB) after 0, 10 and
  14 replies, the 2-bit tier with its MTP draft after 17 (swap still growing at 8% free). On the replies it
  finished it wrote about 61 tokens/s (2-bit, with the draft) and 45 (3-bit, without), and its 3-bit replies
  score 94.0% (10 replies).
- **TensorFold** is slow here (12.5 tokens/s); its task set was skipped, it would have taken over an hour.
- **Strata**: its larger Compact-v3 pack (15.3 GB) took free memory from 18% to 2% within two seconds of loading
  and was killed by the guard; the row is its smaller pack, the one it publishes for 16 GB Macs. Its default
  cache is 8-bit.
- **Locals and stock MLX** scored by the same build in float32: 97.0% and 97.1%. The two engines compute the
  same model equally closely.
- **The task set does not separate the builds** (105 to 115 of 120, each within the others' intervals).
- The two Locals speed rows are not a clean test of the drafting head: the defaults run was made with the model
  thinking, the other with thinking off.

Engines adapted or tried without success:

- **MTPLX 3.1.0**: its own Qwen4 packs need 24 GiB or more in memory (published). On Locals' build: "at least
  18.3 GiB resident plus 8 GiB system headroom is required". On oMLX's 2.5-bit build it keeps the n-gram table in
  memory ("27.9 GiB resident"). Its converter (`mtplx forge`) accepts that build but has to load it whole to
  verify it (35 GiB), and its other recipes need the unquantised release.
- **Rapid-MLX 1.1.9**: its own Qwen4 entry "needs a Mac with at least 32 GB". On oMLX's build it refuses at
  preflight, and with the preflight skipped its SSD offload cannot read the build's table.
- **TensorFold on other builds**: it cannot admit Locals' build ("MissingFlashTensor") and plans 23 GiB for
  oMLX's build against a 16.8 GiB ceiling.
- **ds4**: built from source here. Not run: its only Qwen4 file is 66.3 GB and the disk had 66 GB free, which
  would leave no room for swap. Its converter makes 4-bit files only, from the release. It can be run if about
  15 GB more disk is freed.
- **Splash, mlx-serve**: macOS 26. **Swiftlet**: no Qwen4 support.

## Locals' Qwen4 build, re-quantized (17 December)

**What was changed.** Nothing but the numbers inside the build's 3- and 4-bit tensors: the same tensors, the
same bits a tensor, MLX's same groups of 64, the same file names, so the engine, its speed and its memory are as
before. The old build rounds every weight to the nearest of its group's levels (MLX's min/max rule). The new one
rounds a column at a time and carries each column's error to the columns not yet rounded, through the inverse of
the second moment of what that tensor reads on calibration text (GPTQ, Frantar et al. 2022: a closed-form
procedure on the frozen model, no training); a group's scale and bias are picked from six ranges by the error
they leave. A routed expert gets a moment of its own, over the tokens routed to it, weighted by the routing
weight squared and shrunk toward the layer's mean; an expert's down projection is rounded against what its
already-rounded gate and up projections give it. Scripts: `build/requant_qwen4.py` (the pass),
`build/assemble.py`, `build/eval_build.py`.

**Calibration text.** 75k tokens: 343 prompts (prose, code, JSON, small tasks; none is one of the benchmark's
prompts, and the task generators run under another seed) with replies written by Inkling 2 Mini. Qwen4's own
server was stopped by the memory rule after 20 replies, so those 20 texts (8k tokens) were kept as held-out
text instead, beside 32 held-out prompts answered by Inkling (6k tokens).

**The pass.** The release is streamed once (114 GB) and run a layer at a time in float32 over all the texts;
each layer's tensors are rounded while its release weights are loaded. 2 minutes a layer on this Mac, 80 minutes
of computing in all, 16 GB of memory at the peak, lowest free memory 29%.

| Measured | Old build | New build |
|---|---|---|
| Error a layer adds to the streams on held-out text, mean of 40 layers | 0.041 | 0.015 (3.1 times less by layer, from 1.8 to 8.1) |
| The build's first choice is the release's, held-out text by Inkling (4,171 positions) | 90.2% | 93.7% |
| The same on the text Qwen4 wrote (6,941 positions, with thoughts) | 88.3% | 91.6% |
| Benchmark fidelity: tokens that are the release's first choice (95% interval) | 91.3% (89.3 to 93.3%) | **93.4%** (91.3 to 95.2%) |
| Mean log-probability the release gives the reply's tokens | -0.250 | -0.186 |
| Tasks right, of 120 | 110 | 115 |
| Tokens/s, 1 request and 2 at once | 68.1, 105.7 | 68.0, 103.6 |
| Lowest free memory in the run | 5% | 7% |

The old build's replies were scored again in the same pass as the new one's and came out at 91.34% as on 16
December, so the two columns are on the same scale. The intervals of the two builds overlap (the 24 prompts are
few); the held-out rows, on three times as many positions each, show the same 3.3 to 3.5 points.

**Where Locals stands with it.** 93.4% at 68 tokens/s. The three points above it or beside it are Magnitude
(94.0% at 41 tokens/s, sampled), TensorFold (93.7% at 12.5) and llama.cpp (93.1% on 17 replies, no speed). No
engine is both higher and faster than Locals, and Locals is not strictly the highest: the top four are inside
each other's intervals.

**What did not help** (two-layer trials): re-fitting an expert's down projection by least squares to what the
release's projections gave (0.00165 to 0.00160 in layer 0, nothing in layer 1); stronger shrinkage and damping
(no change). More calibration text did: 27k to 75k tokens took layer 0's held-out error from 0.0017 to 0.0013.

**What is left, and the next candidate.** With only the experts rounded and every other tensor exact, the
held-out error of layers 0 and 1 is 0.00058 and 0.00117, against 0.00125 and 0.00222 with everything rounded:
about half of what is left comes from the 1.2 billion weights outside the routed experts (attention, the gated
delta layers, the shared expert), which hold 4 bits and take 0.6 GB. Giving them 6 bits would cost 0.3 GB and
remove most of that half. It was not built: the engine has kernels written for 4 bits there, and the model
already runs at 7% free memory on this Mac. More calibration text (a median expert saw 1,700 tokens for 2,048
inputs) is the other lever, and costs nothing at run time.

**Caveats.** The build was made after the comparison and because of it; the other engines' builds were taken
as shipped. The calibration never saw a benchmark prompt, but the task set and a third of the calibration
prompts come from the same generators (other numbers). One Mac, one run of each set.

## Qwen4 with a bigger context: the engine's read fixed (19 December)

Locals only, on the build of 17 December (drafting head off), same set L as below, one server, one request at a
time. "After" is the engine with the change this report came in with (a prompt's pass in less memory: CHANGELOG,
0.2.3); "before" is upstream main as measured on 18 December.

| Document | Before | After: right answers | Reads, tokens/s | First token of a follow-up | Writes, tokens/s |
|---|---|---|---|---|---|
| 930 tokens | 12 of 12, follow-up 1.49 s | 12 of 12 | 506 | 0.19 s | 71.9 |
| 1,939 tokens | 12 of 12, follow-up 0.21 s | 12 of 12 | 579 | 0.20 s | 69.7 |
| 2,863 tokens | 12 of 12, follow-up 4.47 s | 12 of 12 | 612 | 0.20 s | 68.8 |
| 3,860 tokens | stopped at 3% free memory | 12 of 12 | 585 | 0.21 s | 68.0 |
| 7,708 tokens | not reached | 12 of 12 | 581 | 0.23 s | 68.2 |
| 15,373 tokens | not reached | 12 of 12 | 535 | 0.28 s | 67.5 |
| 23,099 tokens | not reached | 11 of 12 | 489 | 0.33 s | 66.6 |
| 31,497 tokens | not reached | 12 of 12 | 438 | 0.4 s for one follow-up, 71 s for the other | 65.6 |

All eight sizes finished: 95 of 96 answers right, lowest free memory 5% (reached in the 32,000-token documents;
8 to 9% at 24,000 in the probe runs). So the context this model has room for on a 24 GB Mac went from about 3,000
tokens to about 32,000, with 24,000 the size that runs with a margin. A probe at 40,000 tokens was stopped by the
memory rule (4% free).

What was wrong, each measured before it was changed (`bench/read_mem.py`, `bench/layer_mem.py`, `bench/ctx_probe.py`):

- **A read held 1.4 to 1.7 GB over the weights for a 1,024-token pass**, beside a model that leaves this Mac
  about 2.5 GB. The state a token keeps is only 26 KB. Two causes: each layer's cache was evaluated at the end of
  the pass and kept what it was cut from until then (14 MB a layer, 0.6 GB by the last layer), and the GPU was
  handed all 40 layers before it finished the first, so their buffers were all allocated at once. Now each layer's
  cache is evaluated with the layer, and where the weights leave under 8 GB the pass waits for each half of a
  layer: 0.36 to 0.7 GB for 1,024 tokens (growing with the context before them, 1.1 GB at 16,000). The n-gram
  layer's gate (0.66 GB at once) is made 128 tokens at a time.
- **Exact:** the output of a 2,600-token read, every cache array and the next token's logits are bit for bit those
  of upstream main (44 arrays, `bench/read_same.py`), waiting or not. A first version that sliced the n-gram layer's
  matrix products was not (they round differently on fewer rows) and was dropped.
- **Cost:** waiting reads 4.5% slower in process (619 against 648 tokens/s at 4,000 tokens); a Mac with 8 GB or
  more beside the weights does not wait.
- **Follow-ups read the document again** for three reasons, all fixed: the server kept room for a 2,048-token read
  this model never makes (1.5 GB, so no copy of a long document's state was kept); it counted a token's state as
  41 KB where it is 25.6; and it kept no prefix under 1,024 tokens (now 256 for this model). A fourth is the
  server's and concerns every model: a system message under 4,096 characters that starts like an earlier, different
  one was never kept.
- **Still there:** at 32,000 tokens the second follow-up is read again (71 s): the memory guard has no room for a
  second copy of an 0.8 GB state. Reading slows with the context (612 tokens/s at 3,000, 438 at 32,000). Next
  candidate for both: a kept prefix shared with the running request instead of copied.
- **Limits:** one run a size, four documents each; one Mac; no other engine ran these sizes (stock MLX on the same
  weights was stopped at 2,000 tokens on 18 December). The load guard's swap line was 1 GB for this run (the
  benchmark's own rule) where earlier runs used 600 MB. `sets.long_doc` got more names for documents past 28,000
  tokens; smaller documents are unchanged. Tests: 838 passed, 827 skipped for models not on this disk.

## Can Locals' Qwen4 build match the release at 99%? (18 December)

**No rounded build can, on this Mac or a larger one.** Measured by `build/curve.py`: the release streamed once and run a
layer at a time in float32, and beside it variants whose layer weights are release + a x (build - release), with a
for the routed experts and a for every other rounded tensor of a layer (a = 1 is the build of 17 December, a = 0.5
stands for about one more bit). The share of positions where a variant's first choice is the release's, on the
held-out texts (4,171 positions written by Inkling; 6,941 written by Qwen4):

| Rounding error left (experts, others) | Held-out | Qwen4's own text |
|---|---|---|
| 1, 1 (the build) | 93.6% | 91.9% |
| 1, 0 (only the experts rounded) | 94.3% | 92.8% |
| 0, 1 (only the other tensors rounded) | 96.0% | 94.3% |
| 0.5, 0.25 | 96.3% | 95.3% |
| 0.25, 0.25 | 97.2% | 96.0% |
| 1/16 | 97.5% | 97.1% |
| 1/64 | 97.6% | 97.5% |
| 1/256 | 98.3% | 98.4% |
| 1/1024 | 99.5% | 98.9% |

(Rows 2 and 3 are from a first pass whose variant weights were cast to bfloat16; that cast put a floor near 97.3%
under its smaller steps, so the pass was run again with float32 weights. `build/runs/curve_bf16.log`, `curve.log`.)

- The model amplifies small differences: a weight error 1,024 times smaller leaves the last layer's stream error
  only 18 times smaller (0.0645 to 0.0036). The cause was not isolated; its hard choices (the experts a token is
  routed to, the positions the indexed attention keeps) are the likely one.
- The error at a = 1/256 is below the precision the release's own weights are stored in (bfloat16), and gives
  98.3%. 99% is at the level of the model's numerical noise. The best builds of other engines measured 94.0%.
- Most of the loss is the routed experts' rounding (exact experts: +2.4 points; everything else exact: +0.7).
  About 96% needs one more bit on the experts: about 4 GB more memory, on a Mac where the model runs at 7% free.

**Candidate at the same memory, tested on two layers: bits by expert.** Every expert's gate and up projections
rounded at 2, 3 and 4 bits (`requant_qwen4.py --bitscan`), and the best split of the same total bits: 57 to 67
experts of a layer at 4 bits, as many at 2. The experts' error on calibration text falls to 0.72 (layer 0) and
0.65 (layer 1) of what 3 bits everywhere leaves, which is 0.83 of it in amplitude: by the table above, about half
a point of fidelity. It needs 2- and 4-bit expert kernels in the engine. Not built.

**Replies of 2,048 tokens (set S with `--speed-tokens 2048`).** Locals 68 tokens/s for one request and 103 for two
at once, as with 256-token replies; the memory rule stopped it in the second round of two at once (4% free), so
4 and 8 at once cannot be run for this model on this Mac. Stock MLX on the same weights: 28 tokens/s for one,
stopped at two at once.

## Longer contexts and tool calls (18 December)

Three more sets on the builds that are on this Mac, Locals on its updated builds only (Qwen4: the build of 17 December, drafting head off). The other engines' builds had been deleted to free the disk, so the engines here are Locals, stock MLX on the same weights (through Locals' server, `--engines mlx`), and llama.cpp on its Inkling file.

**Set L, long documents** (`bench/sets.py`, `long_doc`): a generated logbook is the system message; three questions with a number for an answer (one entry's value, another's by another key, a sum over two entries far apart), then a 128-token summary. Four documents a size. The first question is cold (its time to the first token is the reading); the two after it find the document already read if the server keeps it. A run is stopped under 5% free memory, and a question never reached counts as not answered.


Inkling 2 Mini, documents of 2,000 to 16,000 tokens:

| Engine | Size finished | Right answers | Reads, tokens/s | First token of a follow-up | Writes, tokens/s | Lowest free memory |
|---|---|---|---|---|---|---|
| Locals | 1,847 tokens | 12 of 12 | 300 | 0.51 s | 38.4 | |
| Locals | 3,663 tokens | 11 of 12 | 306 | 0.50 s | 40.3 | |
| Locals | 7,304 tokens | 11 of 12 | 299 | 0.52 s | 39.0 | |
| Locals | 14,595 tokens | 9 of 12 | 287 | 0.57 s | 37.2 | |
| **Locals, all** | all sizes | **43 of 48** | | | | 5% |
| Stock MLX | 1,847 tokens | 12 of 12 | 274 | 6.75 s | 17.4 | |
| Stock MLX | 3,663 tokens | 12 of 12 | 261 | 14.00 s | 17.3 | |
| **Stock MLX, all** | stopped: at 8000 tokens, document 0, question 0 | **24 of 48** | | | | 3% |
| llama.cpp | 1,847 tokens | 12 of 12 | 93 | 1.09 s | 16.0 | |
| llama.cpp | 3,658 tokens | 2 of 3 | 82 | 1.30 s | - | |
| **llama.cpp, all** | stopped: at 4000 tokens, document 0, question 3 | **14 of 48** | | | | 8% |

Qwen4-35B-A3B, documents of 1,000 to 3,000 tokens:

| Engine | Size finished | Right answers | Reads, tokens/s | First token of a follow-up | Writes, tokens/s | Lowest free memory |
|---|---|---|---|---|---|---|
| Locals | 929 tokens | 12 of 12 | 620 | 1.49 s | 72.1 | |
| Locals | 1,939 tokens | 12 of 12 | 632 | 0.21 s | 70.2 | |
| Locals | 2,862 tokens | 12 of 12 | 614 | 4.47 s | 68.6 | |
| **Locals, all** | all sizes | **36 of 36** | | | | 4% |
| Stock MLX | 929 tokens | 12 of 12 | 485 | 1.88 s | 32.5 | |
| Stock MLX | 1,941 tokens | 1 of 1 | 517 | - | - | |
| **Stock MLX, all** | stopped: at 2000 tokens, document 0, question 1 | **13 of 36** | | | | 3% |

![Inkling 2 Mini, long documents: reading](charts/quad-inkling-long-read.svg)

![Inkling 2 Mini, long documents: a follow-up's first token](charts/quad-inkling-long-follow.svg)

![Inkling 2 Mini, long documents: writing](charts/quad-inkling-long-write.svg)

![Qwen4-35B-A3B, long documents: reading (18 December)](charts/quad-qwen4-long-read.svg)

![Qwen4-35B-A3B, long documents: a follow-up's first token (18 December)](charts/quad-qwen4-long-follow.svg)

![Qwen4-35B-A3B, long documents: writing (18 December)](charts/quad-qwen4-long-write.svg)

**Set C, tool calls** (`sets.calls`): 32 requests with four tools offered, each needing one call with given arguments; not streamed, one at a time.

| Model | Engine | Right calls | Median seconds a call | Lowest free memory |
|---|---|---|---|---|
| Qwen4 | Locals | 32 of 32 | 1.39 | 6% |
| Qwen4 | Stock MLX | 32 of 32 | 2.61 | 3% |
| Inkling 2 Mini | Locals | 32 of 32 | 3.07 | 13% |
| Inkling 2 Mini | Stock MLX | 32 of 32 | 6.72 | 7% |
| Inkling 2 Mini | llama.cpp | 32 of 32 | 5.24 | 15% |

![Qwen4-35B-A3B, tool calls](charts/quad-qwen4-tools.svg)

![Inkling 2 Mini, tool calls](charts/quad-inkling-tools.svg)

![Qwen4-35B-A3B, tasks](charts/quad-qwen4-tasks.svg)

![Inkling 2 Mini, tasks](charts/quad-inkling-tasks.svg)

What the three sets show, and what they do not:

- **Inkling 2 Mini.** Locals is the only one of the three that finished every size, up to 14,600-token documents (43 of 48 right; the five misses are at the larger sizes, which the others never reached). It reads at 300 tokens/s against 265 (stock MLX) and 89 (llama.cpp), starts a follow-up answer in 0.5 s because it keeps the document, and writes at 38 tokens/s against 17 and 16. Stock MLX kept nothing between questions (a follow-up takes as long as the first) and was stopped by the memory rule at 8,000 tokens; llama.cpp was stopped at 4,000 (swap 1 GB up at 8% free).
- **Qwen4.** On a 24 GB Mac this model leaves room for about 3,000 tokens of context: an earlier try with 4,000-token documents was stopped at 3% free. Within that, Locals answered 36 of 36, reads at 609 tokens/s against 490 and writes at 70 against 33; stock MLX was stopped in the 2,000-token documents. Locals' own lowest reading was 4% (one sample, so the rule did not fire).
- **Not consistent on Qwen4:** Locals started follow-ups in 0.21 s on the 2,000-token documents but in 1.5 s and 4.5 s on the 1,000 and 3,000-token ones, so there the document was read again. Not looked into yet.
- **Tool calls do not separate quality:** every engine made 32 right calls of 32. They separate speed: Locals is about twice as fast a call as stock MLX on both models, and 1.7 times llama.cpp on Inkling.
- **Limits.** Three engines for Inkling and two for Qwen4; "right answers of all asked" mixes accuracy with how far an engine got before the memory rule, and the charts say so. On the sizes every engine finished, all of them answered everything. One run each. Runs that are void and kept in `runs/stopped/`: the first design put the document in the user message (Locals keeps a prompt at message boundaries only for these models, so nothing was reused), and answers were limited to 64 tokens (a third were cut before their last line).

Charts (`charts/quad-*.svg`, `-dark` variants): speed across, quality up, each engine a logo, the plane cut in four at the median engine on the chart. `quad-qwen4-1`, `quad-qwen4-2`, `quad-inkling-1`, `quad-inkling-2` redraw the comparison above with Locals' updated build only; `quad-<model>-long-read`, `-follow`, `-write` are set L. Logos are the projects' own, from their repositories, used to name them. Drawn by `bench/quad.py`. The Qwen4 long-document charts are of 18 December, before the engine's read was fixed (the section of 19 December has the numbers since).

**Rounding, a trial that is parked:** re-fitting every group's scale and bias by least squares after the rounding, then rounding once more under them, took the held-out error of layers 0 and 1 from 0.00125 and 0.00222 to 0.00114 and 0.00208 (6 to 9% less) at about twice the time a layer (`build/requant_qwen4.py --rescale 1`). No build was made with it. 390 more calibration prompts are written (`build/calset.py`, `more()`), their texts are not.

## What each engine does for speed (published by each project, not measured here, except where measured above)

| Engine | Weights | Drafting | Cache and other lossy settings |
|---|---|---|---|
| Locals | 3 to 8-bit mixed builds of its own | on by default, checked against the model (exact up to rounding) | none by default |
| oMLX | its own "oQ" mixed precision, down to 2 bits for small Macs | opt-in per model (read in its code: `mtp_enabled` is off by default) | cache quantisation, INT8 prefill and "SpecPrefill" exist and are off by default (read in its code) |
| MTPLX | its own packs | on by default, claimed exact | "S-mode" (8-bit cache and activations) is opt-in: "about 6% worse quality" by its own text |
| llama.cpp | GGUF | off by default | cache f16 by default; sampling defaults are not greedy |
| Splash | converts at load | always on | **INT8 cache by default** |
| mlx-serve | MLX builds | on by default | int8 prefill and a "fast decode" that "can slightly change output" on by default |
| Kapitsa, Rapid-MLX | pick by memory, down to **2 bits** on 24 GB | on | |
| Strata | its own packs | on by default | Q8 cache by default; optional expert skipping |

## Limits

- **One Mac, one day, a Mac at its memory limit.** Both models take 15 to 17.5 GB of 24. Runs were stopped under
  5% free memory or when swap had grown 1 GB (the rule fixed for this benchmark), which cut several sets short.
  A Mac with more memory would rank these engines without that filter.
- **Small sets.** 24 prompts (about 3,600 to 3,800 scored tokens an engine) and 120 tasks. Fidelity differences
  under about one point and task differences under about eight are not established.
- **Qwen4's reference pass ran once**, over the replies collected by then; a new engine's replies need the 114 GB
  streamed again.
- **Inkling's "release" is itself quantised by its maker**; it is the reference, not an unquantised model.
- **Rival configurations.** oMLX and MTPLX ran with a guard relaxed, which their defaults refuse on this Mac.
  llama.cpp ran Inkling without its draft model, and Homebrew's build (b12977) is older than the newest (b13358,
  published). Each engine ran the largest build of Qwen4 that fits here, so builds differ in bits as well as in
  quantiser.
- **The memory rule changed once during the Qwen4 runs** (protocol, change 13): the swap line now counts only
  under 10% free memory.
- **Other model jobs ran on the Mac during the morning runs** (07:08 to 07:52). None overlapped a
  speed set; one overlapped Locals' Inkling task set, which is not timed.
- **Thinking.** Inkling 2 Mini writes a line of thought even at effort 0 on every engine; it counts as tokens.
- **Not measured at all:** long contexts, tool calls, sampling at temperature above 0, more than two requests at
  once, a third model. ZAYA1.5-8B-Diffusion was dropped after two runs (Locals 112 / 265 /
  326 tokens/s for 1 / 4 / 8 requests; Locals and stock MLX both 93.9% against its release on the same weights).

## Files

- `bench/`: the sets (`sets.py`), the client (`client.py`), the reference scorer (`ref_score.py`), the report
  (`report.py`, `rows.json`), the downloader and the run scripts.
- `charts/`: the quadrant charts, light and dark (`bench/quad.py` draws them).
- Not in the repository: every run's replies, timings, memory and server logs (`runs/`, 13 MB), the other
  engines' installs, and the re-quantized build's scripts and logs (`build/`), which belong to that change.
