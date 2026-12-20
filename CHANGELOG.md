# Changelog

## 0.2.3 (unreleased)

- A speed-and-quality comparison with other Mac engines on Inkling 2 Mini and Qwen4-35B-A3B (a 24 GB M4 Pro, 16
  to 19 December 2026): `docs/measurements/engine-quality/` holds the report, the method written before the
  engines were compared, every command, the charts and the scripts; a summary is section 18 of
  `docs/benchmarks/README.md`. On Qwen4-35B-A3B Locals is the fastest (68 tokens/s for one request, oMLX 56) and
  its converter's build mid-field on fidelity to the release (91.3%; the best builds 93 to 94%). On Inkling 2
  Mini for one request oMLX and MTPLX are faster (41 and 43 tokens/s against 33) with their memory guards
  relaxed, and Locals leads with two at once.
- Qwen4-35B-A3B reads long texts on a 24 GB Mac: documents of up to 31,500 tokens are read and answered, where a
  4,000-token one took the Mac to 3% of its memory free. The output is the same bit for bit.
  - A prompt's pass held 1.4 to 1.7 GB over the weights for 1,024 tokens, where that Mac has 2.5 GB beside this
    model and a token's own state is 25.6 KB. Each layer's cache was left for the pass's end, and kept what it was
    cut from (14 MB a layer, 0.6 GB by the last); and the layers were handed to the GPU without waiting, so every
    layer's buffers were held at once. A pass of 128 tokens or more now evaluates a layer's cache with the layer
    (`qwen4_fast._held`), and where the weights leave under 8 GB it waits for each half of a layer
    (`qwen4_fast.read_waits`; `LOCALS_QWEN4_READ_WAIT=1` or `0`): 0.36 to 0.7 GB, for 4.5% of the reading speed
    in process (619 tokens/s against 648). The n-gram layer's gate, 0.66 GB at once, is made 128 tokens at a time
    from the two projections of the whole pass (`PLE.SLICE`).
  - The server kept no prefix for this model's follow-up questions. Its guard counted 41 KB a token (now the
    model's own count, `kv_bytes_per_token`) and the room of a 2,048-token read whatever was left to read
    (`read_room_by_size`), and a prefix under 1,024 tokens was not kept (`checkpoint_tokens` = 256). The first
    token of a question about a document already read: 0.19 s after 930 tokens where it was 1.49, 0.20 s after
    2,863 where it was 4.47.
  - For every model: a system message under 4,096 characters that starts as an earlier, different one was read
    again for every question about it. What the two share is too short to keep, so the whole message is kept.
  - Measured through the server on an M4 Pro with 24 GB, four documents a size, three questions each, a number
    to find or add up from the text (one run a size):

    | Document, tokens | Right | Read, tokens/s | A follow-up's first token | Written, tokens/s |
    |---|---|---|---|---|
    | 930 | 12 of 12 | 506 | 0.19 s | 71.9 |
    | 1,939 | 12 of 12 | 579 | 0.20 s | 69.7 |
    | 2,863 | 12 of 12 | 612 | 0.20 s | 68.8 |
    | 3,860 | 12 of 12 | 585 | 0.21 s | 68.0 |
    | 7,708 | 12 of 12 | 581 | 0.23 s | 68.2 |
    | 15,373 | 12 of 12 | 535 | 0.28 s | 67.5 |
    | 23,099 | 11 of 12 | 489 | 0.33 s | 66.6 |
    | 31,497 | 12 of 12 | 438 | 0.4 s, or 71 s read again | 65.6 |

    The Mac's memory was 5% free at the lowest, at 31,497 tokens (8 to 9% at 23,099 in earlier runs). Before, the
    first three sizes ran (36 of 36 right) and the fourth was stopped at 3% free.
  - Not done: at 31,497 tokens one follow-up in two is read again, since no second copy of a 0.8 GB state fits
    (a kept prefix shared with the running request, not copied, is the next thing to try); a 40,000-token
    document took the Mac to 4% free and was stopped; reading slows with the context, 612 tokens/s to 438.
    Nothing here was run on a Mac with more memory, where the pass does not wait.
- Meta's Muse Glimmer 1.5 runs in Locals: `--model muse-glimmer` (`meta-models/Muse-Glimmer-1.5-30B`, released
  2026-12-18; `convert_muse.py`, `muse_fast.py`; mlx-lm 0.32.2 has the architecture), and with AtomicChat's
  uncensored adapter `--model muse-glimmer-uncensored` (`models/muse_glimmer.py`). A dense model of 29.6B parameters
  (1.8B of them a vision encoder, which Locals does not run): 52 layers of width 6,656 with a gated attention and a
  SwiGLU feed-forward of 19,968, three layers in four attending to the last 2,048 tokens. Every token reads every
  weight, 12.5 GB of them at 4 bits, so one request writes at the speed the Mac's memory is read, in any engine.
  - The build is Meta's own 4-bit weights, as trained: `python -m locals.convert_muse` reads
    `meta-models/Muse-Glimmer-1.5-30B-INT4` (quantization-aware distilled from the bfloat16 model; a byte for two
    codes, a float16 scale and offset for 256 weights) a file at a time, each downloaded, converted and removed, and
    rounds no weight again: the codes' bytes are MLX's as they are, each scale is written for its two groups of 128
    and the bias is scale * offset in float16 (the build's weights are within 0.07% of the release's formula, whose
    own rounding to bfloat16 is 0.17%). 14.8 GB, text only; mlx-lm's own `muse_glimmer` loads it. The first command
    that names the model makes it (a 14.4 GB download).
  - In the engine nothing of the model is joined or copied: its feed-forward's two input projections stay two
    matrices (joined as other models' are, 7.8 GB of new buffers beside the weights made a 24 GB Mac swap: 6
    tokens/s where the plain modules wrote 16), and a prompt is read through MLX's 4-bit product, never a
    dequantized matrix (timing that choice alone took the Mac to 1% of its memory free). The engine's logits are
    the model's: its output layer's times 0.196 before the cap (`kernels.post_logits`; without it every likely
    token was at the cap at once, and replies drifted and looped). Grammars are walked, as Inkling 2's, and the
    prompt cache is 0.5 GB where the weights leave no room for more.
  - Several requests at once: the engine's tuned kernels take groups of 64, in which this model's scales and biases
    are 1.7 GB against 0.9 in groups of 128 (with 64, four requests at once left a 24 GB Mac 7% of its memory free;
    with 128, 16%). So the build's layers have a class of their own (`muse_fast.MuseLinear`): MLX's kernel, or
    `fragh` for groups of 128 (`qmv_frag.launch_h(..., GS=128)`, a kernel of its own made from `fragh`'s text, its
    product that of groups of 64 bit for bit), whichever is faster for a shape at a number of rows on this GPU,
    timed as the model loads (some 8 s). On an M4 Pro `fragh` takes the feed-forward's matrices from 4 rows (0.65 ms
    against 0.75; 0.70 against 1.30 at 8).
  - The uncensored one is AtomicChat's edit (`AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF`): a rank-1 LoRA on
    every layer's attention output and feed-forward output weights and on the embedding, 105 places, that takes a
    direction d out of what each writes, W + B A = (1 - d d')W. `python -m locals.convert_muse --adapter` checks
    that it is one (against the build's 4-bit weights its A is -d'W to a cosine of 0.988 to 0.997; another shape is
    refused) and makes a build that links the first one's weight files and holds the 105 directions, 3 MB; the
    model clears each output of its direction as it runs (`ClearedNorm`, `ClearedEmbedding`), so no weight is
    rounded again and none of the direction is left. The first command that names it makes both builds (the
    adapter is a 9 MB download).
  - A reply is messages to recipients (`formats.MuseGlimmer`): `to=self` the reasoning (`reasoning_content`),
    `to=user` the answer, `to=commentary` text before calls, `to=NAME` a call in `<atem:function_calls>` tags,
    parsed to `tool_calls` with values typed by the tool's schema. The template has efforts low to xhigh and no
    switch: thinking off is `low`. A reply held to a JSON schema or a regular expression starts after the answer's
    header. Calls are parsed from the model's own form (32 of 32 right calls in the benchmark's set); there is no
    grammar for them yet.
  - On an M4 Pro with 24 GB (the GPU allowed 20 GB), through each server at temperature 0, 256 tokens each, for 1,
    2, 4 and 8 requests at once: 16.0, 27.3, 35.0 and 66.8 tokens/s, where mlx-lm 0.32.2's own server on the same
    build writes 16.1, 15.7, 15.5 and 14.7 (it answers them one after another: the median first token of eight
    comes after 61 s, Locals' after 4.0). The first token of one request: 0.92 s (mlx-lm 0.74). The replies are
    mlx-lm's token for token on the 24 prompts of the fidelity set (3,504 tokens), and the patched modules' logits
    are the plain ones' exactly (33 of 33 positions, difference 0); the build's weights computed in float32 choose
    the same token at 99.94% of them. Tasks with one right answer: 120 of 120 (mlx-lm: 40 of the 40 it was asked);
    tool calls 32 of 32; questions about documents of 1,700 and 3,350 tokens 24 of 24, read at 91 tokens/s, a
    follow-up's first token in 1.1 s. With the adapter: 15.7, 25.7 and 34.7 tokens/s for 1, 2 and 4 at once (8 was not run: about 66 by
    the other build's 66.8 and the adapter's 1 to 2%), 120 of
    120 tasks, 32 of 32 tool calls. The Mac's free memory stayed at 16% or more in every set.
  Every engine change is for Muse Glimmer alone (`fuse_model` sends it to `muse_fast.fuse`; `post_logits`,
  `_dense_ok` and `ReplyStream` by its module, its mark and its format; `fragh` for other models is the text it
  was). Not done: a grammar for its calls; images and video; the DFlash-2 draft model Meta ships with it (1.8 GB
  more beside the weights; a pass of 8 rows costs this Mac 1.9 steps, which is what drafts would be verified at);
  prompt-lookup drafts for one request (its windows are not rewound); the replies' fidelity to the bfloat16 release
  (59.6 GB, to be read from the hub a layer at a time) and other engines' fidelity and tasks (llama.cpp on Meta's
  GGUF of the same weights wrote 13.8, 15.4 and 27.5 tokens/s for 1, 2 and 4 at once and was stopped there);
  what the adapter does to the model's answers (of four questions asked of both builds, the one refusal stayed
  one); a Mac with more than 24 GB, and one with macOS's own GPU limit.
  [Its numbers](docs/benchmarks/README.md#17-metas-muse-glimmer-15-m4-pro-24-gb).
- Inkling 2 reads long texts in less memory: a 30,000-token prompt is read on a 24 GB Mac, where it was stopped
  three times for memory. Inkling 2 only (Inkling 2 Mini and Inkling 2 Mini Base); `LOCALS_KV_BITS=16` keeps the
  keys and values in bfloat16.
  - The eight full visits keep their keys and values in 8 bits (`qkv.QuantizedKVCache8`, groups of 64, as Flint's):
    17 KB a token where bfloat16 is 33. A step attends to them in place (`qkv.attend` with the distance's bias and a
    sink a row), a pass over several tokens reads them unpacked. On Inkling 2 Mini Base after 8,000 tokens, an M4 Pro
    with 24 GB: the state 0.37 GB where it was 0.49, the same top token as bfloat16 at 48 of 48 places with the same
    tokens fed to both (0.003 nats apart on average, 0.04 at most), the greedy text the same for all 48, the prompt
    read at 276 tokens/s (277) and a step at 29.8 tokens/s (29.0). On Inkling 2 Mini in November, after 27,000
    tokens: 0.84 GB where it was 1.26, the same top token at 48 of 48.
  - A full layer scores a chunk's queries a block at a time, and each block is now evaluated before the next is
    made. In one evaluation every block's scores were held to its end, as many as the chunk times the context
    whatever the block: a 512-token chunk held 0.8 GB after 2,000 tokens, 1.25 after 10,000, and would hold 2.4
    after 30,000. Now 0.8 GB at any length (measured to 12,000: the read's highest 1.32 GB over the weights where it
    was 1.83, at 264 tokens/s where it was 271). The result is the same bit for bit.
  - A state with 8-bit keys saved to the SSD loads as it was saved: mlx-lm hands the triples back as lists, which
    nothing here took for 8-bit keys, so the first request that started from such a prefix failed.
  - On that Mac, through the server, Inkling 2 Mini Base: 17,426 tokens read at 282 tokens/s with the server's own
    settings (11% of the Mac's memory free at the lowest); 29,890 tokens in 120 s (249 tokens/s) and the reply at 23
    tokens/s with `--cache-gb 0.25` (11% free at the lowest). After a restart the same prompt answers after 7.0 s,
    again after 6.7 s, and with another ending after 6.8 s, from the SSD's copy at 28,672 tokens (9% free at the
    lowest). Inkling 2 Mini with its draft model, a 2,740-token conversation: 34 and 39 tokens/s, 99 of 158 and 154
    of 184 drafted tokens kept.
  - Not measured: 30,000 tokens with the server's own prompt cache (its copy of the state in memory would take
    another 0.7 GB), anything longer, and Inkling 2 Mini on long texts since November. The server now says 174,080
    tokens fit beside the weights (92,160 before): that counts the GPU's limit, not what the Mac's other programs
    hold. The idea of 8-bit keys and values by default for this model is Strata's (github.com/Niko1221/Strata,
    `--kv-q8`).
- Thinking Machines' Inkling 2 Mini Base runs in Locals: `--model inkling-base` (`thinkingmachines/Inkling-2-Mini-Base`,
  released 2026-12-11: Inkling 2 Mini before post-training). Its release has the same tensors as Inkling 2 Mini's,
  name for name and shape for shape, with other values (the same bytes are only the vision tower's backbone, which
  the build leaves out, the routers' biases and the experts' scale constants), the same tokenizer, no draft model and no chat template, and it ends a text with `<|endoftext|>`. So it runs on
  Inkling 2 Mini's model code, kernels and engine as they are, and what is new is around them:
  - The first command that names it makes its build with `python -m locals.convert_inkling --repo
    thinkingmachines/Inkling-2-Mini-Base` (the 19.5 GB release into 15.6 GB, as Inkling 2 Mini's: experts as released
    or 4-bit, attention, embedding and output layer 8-bit). The converter refuses to start on a disk without room for
    both. `--link` (for either model) leaves the experts of layers 0 to 19, which a build holds as released anyway, in
    the release's own file and links it: 4.1 GB beside a release that stays, instead of 15.6. The model takes those
    tensors from the linked file under the release's names and reads nothing else of it; a linked build's weights
    are a whole build's, tensor for tensor (a test on a small model), and its size on this Mac's GPU is counted from
    what it uses of that file.
  - It is asked for text: `/v1/completions`, and Ollama's `/api/generate` with `raw`. A chat request (OpenAI's,
    Anthropic's, Ollama's) is refused with the reason, since the release has no chat template and Locals makes none
    up. A prompt is encoded as it is: the model gives `<|begin_of_text|>` a probability under 0.0001 after
    `<|endoftext|>`, and a text with it in front costs 2.07 nats a token where the text alone costs 2.02.
  - A raw prompt keeps its prefixes, on Inkling 2 only (`server.Server._text_checkpoints`; Inkling 2 Mini's text
    requests too). The model's state cannot be cut back to a shorter prefix, so a text prompt asked again, or one
    that shares its start with the last, was read whole each time. Now its end is kept in the prompt cache and the
    last multiple of 2,048 tokens before it also on the SSD, as a conversation's prefix is. On an M4 Pro with 24 GB:
    a 2,446-token prompt asked again answers after 0.08 s (7.8 s before), the same prompt with another ending after
    0.15 s (7.8 s), a 7,561-token prompt asked again after 5.3 s (25.5 s; from the multiple at 6,144, its end's copy
    not fitting beside the weights there). A request that starts from a kept prefix computes what the request that
    kept it computed, bit for bit, from the prompt cache or from the SSD. A prompt read to a kept prefix and on from
    it is not bit for bit a prompt read whole: the first part goes through a single text's cache and the batch's
    after it, the whole read through the batch's alone, and bfloat16 rounds the two arrangements differently (on the
    real weights, the same 48 tokens fed to both: the same top token at 46 positions, 0.005 nats apart on average,
    and the greedy texts part at the fifth token). `LOCALS_TEXT_CHECKPOINTS=0` reads every text prompt whole.
  - Measured on that Mac (macOS 15.7, MLX 0.32.4, mlx-lm 0.32.2, the GPU's limit at 20,480 MB), through the server,
    256 tokens at temperature 0 after prompts of 300 to 590 tokens, tokens/s while all requests write: 34.8, 57.0,
    81.5 and 94.4 for 1, 2, 4 and 8 at once; mlx-lm's generator on the same build 16.4, 30.9 and 49.3 for 1, 2 and 4.
    Prompts: 300 to 315 tokens/s (mlx-lm 263 to 273). The build loads in 9 to 13 s once its files have been read.
  - Against Inkling 2 Mini, both asked as a base model is (the same converter's builds, one sample of each kind):
    the base model predicts plain text a little better, 2.305 against 2.383 nats a token on documentation, 1.123
    against 1.152 on Python, 2.217 against 2.378 on a changelog, 0.431 against 0.442 on JSON and 1.209 against 1.245
    on a manual page, and the post-trained one a conversation in its own chat format (2.331 against 2.365). Patterns
    shown by example in raw text: 40 of 40 on both. Greedy continuations of a story, a function and a forum post:
    plain text from both, the function token for token the same. So the base model is the better model of text and
    0.64 GB smaller, and not better at the rest of what was tried; sampled text, long texts and other languages were
    not tried.
  - On Inkling 2, a kept prefix whose state is larger than the whole prompt cache is no longer copied into it:
    mlx-lm's cache drops its entries oldest first until the new one fits, so the copy pushed every entry out and
    went last itself, and the request, sharing its keys and values with the copy meanwhile, wrote them again. The
    SSD keeps such a prefix, as before.
  - Longer texts, read with less held at once (for the measurement: chunks of 256 tokens, MLX's pool at 256 MB,
    `--cache-gb 0.25`): 13,808 tokens at 250 tokens/s and 17,466 at 242, the reply then at 26 and 30 tokens/s, with
    11% and 8% of that Mac's memory free at the lowest.
  - Not measured: 8 requests at once on mlx-lm (with 4, that 24 GB Mac had 9% of its memory free), and a
    30,000-token text (three tries, with the server's own settings and with those above, each stopped when the Mac's
    free memory fell to 7%; Inkling 2 Mini, the same code on other weights, read 32,000 tokens at 226 tokens/s in
    November). The build measured is a linked one; a whole build (without `--link`) has not been made from the real
    release.

- Zyphra's ZAYA1.5-8B-Diffusion runs in Locals: `--model zaya` (`models/zaya.py`, `zaya_fast.py`,
  `python -m locals.convert_zaya`; no mlx-lm release has the model). 8.8B parameters of which a token reads 1.3B: 40
  layers of compressed convolutional attention (queries and keys from a convolution over the token and the two
  before it, half of a value from the token before) and one expert of 16 a token. The model drafts for itself: a pass
  runs 16 mask tokens after the text (the canvas), whose states through a draft head and a small Markov head give the
  next 7 tokens, and the next pass verifies them with the model's own output layer, so the text is what one token a
  step writes (at a temperature a drawn draft is kept by the ratio of the two probabilities, and every token keeps
  the model's distribution). The first command that names it makes its build: the 19 GB release a file at a time into
  5.9 GB (experts 4-bit, attention's projections and the embedding 8-bit, routers and convolutions as released). A
  pass of up to 32 rows is kernels of this model's own (the scaled residual with its norm, the convolution with the
  queries' and keys' norm and rotation, the router) and `moe.py`'s for the experts, in place of the plain modules'
  many small operations: a one-token pass of the 40 layers takes 6.3 ms where it took 32. On an M4 Pro with 24 GB, through the server, 128 tokens each at temperature 0, for
  1, 2, 4 and 8 requests at once: 113, 146, 249 and 341 tokens/s, where mlx-lm's generator on the same build and the
  model's plain modules gives 29, 37, 83 and 168. A request alone, 200 tokens: 125 to 131 tokens/s a token a step
  (the plain modules: 22), and with the model's own drafts 148 on code and 178 on JSON, 118 on prose and 121 on a
  worked equation (a pass with a canvas costs that Mac five steps, so drafting pays only where most drafts are kept; a request
  whose drafts lose goes on a token a step and tries again later; `LOCALS_ZAYA_DRAFT=0`: never). A canvas serves two
  passes here where the release's servers run one a pass. Prompts are read at 980 tokens/s, and at 20,000 tokens of
  context a reply is written at 79. Tool calls are Qwen3.5's in `<zyphra_tool_call>` tags (`zaya_xml`). Every engine
  change is for ZAYA alone. Not done: a number-by-number comparison with transformers' or vLLM's code (no PyTorch on
  the Mac it was written on: the model is checked against a NumPy transcription of transformers' code, the kernels
  against the plain modules in float32 on the real weights, 3e-6 apart); in bfloat16 the kernels and the modules
  round differently, and greedy text leaves the plain modules' at the first token whose two best logits are one
  bfloat16 step apart (after 35 to 155 tokens in four of five checks, never in the fifth).
  [Its numbers](docs/benchmarks/README.md#16-zyphras-zaya15-8b-diffusion-m4-pro-24-gb).
- `--model qwen3.8` is the Qwen 3.8 the Mac holds: Qwen3.8-Flash-Next's build on a Mac with 128 GB of memory or more
  (at the release's 8 bits from 256 GB, at 4 below), made from Alibaba's release by the first command that names it,
  and Qwen3.8-27B at 4 bits (`mlx-community/Qwen3.8-27B-4bit`, 15 GB of weights, for 32 GB of memory and up) on a
  smaller one. `qwen3.8-flash` and `qwen3.8-27b` name one of the two on any Mac; Flash-Next is refused with the reason
  where the memory is under 128 GB, and the refusal names the 27B only where that fits (a 16 GB Mac is told its own
  default). `tests/test_qwen38_real.py` (`LOCALS_QWEN38_REAL=1`; nothing downloaded) asks the model a Mac gets, then
  Qwen4-35B-A3B's build if it is there (Flash-Next's code at a size a 24 GB Mac holds), ten questions with one right
  answer each through the server, and stops the server if the Mac runs short of memory. Flash-Next itself has not run
  yet.
- Alibaba's Qwen3.8-Flash-Next (the open weights behind Qwen3.8-Flash: Qwen4-35B-A3B's architecture at 125B
  parameters, 6B a token, released as 8-bit floats) has a converter, `python -m locals.convert_qwen38`: the 185.5 GB
  release a file at a time into a build with its large layers at the release's 8 bits (136 GB of weights; the default
  on a Mac with 256 GB or more) or at 4 (73 GB, the faster one), its 51 GB n-gram table kept byte for byte. It runs as
  `qwen4_moe`, for Macs of 128 GB and up. Its sizes got kernels of their own (the experts' 2,560 inputs and 640 hidden
  units, the hyper-connections' rank of 320), a few rows' step is replayed by MLX in place of being built by Python
  each token (`mx.compile`: the same numbers), the indexer's key of a finished group is one kernel (a draft's check of
  4 tokens: 900 fewer operations), and on a GPU other than an M4 Pro's the model measures how often to hand its layers
  over and what a draft costs when it loads. **The whole model has not run in Locals yet**: it was written against a
  stand-in of the model's real shapes with random weights (`locals/qwen38_standin.py`), whose step on an M4 Pro is
  26.8 ms (37 tokens/s; 28.3 ms before these kernels, and with a third of the work a layer, which stands for a faster
  GPU, 12.8 ms against 16.3 to 17.7). Of the release itself, its tokenizer, its chat template and three of its 131
  weight files have been through Locals: the converter end to end (4.4 GB in 10 s), and a whole layer of the real
  weights through the step's kernels, whose outputs differ from the release's own weights' by 2 to 6% at 8 bits and 15
  to 20% at 4. `python -m locals.qwen38_check` makes that stand-in on any Mac, or takes a build, and reports the step,
  where its time goes and whether every layer took its fast path. Qwen4-35B-A3B writes the same text at the same speed
  as before.
- `locals run` starts faster and wastes fewer steps. What every agent of a run reads first (the project, the task, the
  parts) is an exchange of its own at the start of each conversation, read once by a request of one token before the
  agents start, and so is what a stage's agents read alike (the code the test writers are shown, the failing output
  the fixers read). As the start of each agent's message, every agent asked at once read all of it: six agents with
  2,650-token prompts, Qwen3.5-4B on an M4 Pro, wrote their first tokens after 24 s, now 6 (a model that reads six
  rows in the time of one gains little: Qwen3.8-Flash-Next's stand-in, 6 to 9 s either way). An agent whose write
  leaves fewer tests failing and none of them in its part ends there, where it used to read and run on while its stage
  waited; in a stage with no tests yet it is told so in place of running the check itself (where the check's summary
  says so: pytest's and unittest's are read; under a check with no summary read here, `go test` or `node --test`,
  agents are told what they were before). "Fix a.py so that the tests in test_a.py pass" is no longer read as asking
  for tests (the pattern stopped at the file name's dot, and the agents owned the tests they had to pass). A bug-fix
  task with two parts, the same model, runs of the two harnesses in turn: 37 to 45 s before and 9 to 17 s now in
  Python, 64 to 77 s and 28 to 45 s in JavaScript checked by `npm test` (four runs each, all passed); a task that
  writes three files with their tests is as it was (the model passes it in one to five minutes or fails it, with
  either). `--at-once` sets how many agents work at once (6): on that Mac one request writes at 67 to 79 tokens/s
  alone and 37 a row with six, so fewer are faster where a task is easy for the model. The request helper's branch
  without a stop event raised before sending (an import made `urllib` a local name); nothing used it until now.
- `locals run` on a task its agents get stuck on, from the traces of runs that failed after ten minutes. (1) A test
  run's output is shown without the source of the libraries its tracebacks pass through (`solve.brief_output`): pytest
  printed 4,300 characters of `subprocess.py` for each test that runs a program, and an agent is shown the last 1,500,
  so of five failures it saw one error line. (2) A change an agent tries to make to a file of another part is still
  refused, and is now tried as a version of that part when the stage is picked, and the part gets a fixer in the next
  round: a test writer that had found the fault in `cli.py` was refused three times, and the fixers went to the two
  parts the output named. (3) Whole-task agents are renewed at each repair round: one that has ended, or whose copy is
  no further than the project (as many tests failing), gives way to one that starts from the project as the parts left
  it, shown the failing check, with every file its own. One of the first ones wrote 2,000 tokens a step for nine
  minutes while the run waited for it. (4) An agent that runs the same command five times (also with another number in
  it each time, where it says the same again: the server's loop guard compares calls exactly; a file read a page at a
  time is not that), or that has written and then makes eight calls that change nothing, ends. (5) When the model has
  to plan (the task names no files), the whole-task agents start while it does, on the project and the task alone:
  nothing ran during that call. One of them that passes is taken with the files it named itself, and the parts' files
  its copy does not have are taken out. (6) A test file that no longer loads is ranked below any number of failed
  tests: pytest's "1 error in 0.06s" counted as one failure, and a repair round's pick replaced a project with ten of
  fifteen tests passing by one whose tests did not import. (7) A file name no file can have (a part over 255 bytes, a
  control character) is refused like a path outside the project, in the plan and in the agents' tools: a model with
  random weights wrote 3,000 characters as a name, and "File name too long" ended the run. Measured with Qwen3.5-4B on
  an M4 Pro, runs of the two harnesses in turn: a task the model plans (a small library with its tests) 48 to 71 s in
  six runs, where it took 79 to 164 before these changes (the whole-task agents' first request 0.2 s into the run in
  place of 9 to 12); in four earlier runs, 44 and 63 s, one failed by a fault fixed since, and one left 2 of 15 tests
  failing after four repair rounds and 15 minutes, where the harness before passed all ten of its runs (72 to 164 s).
  The task of three files with their tests shows no difference still: 55 to 134 s or a failure after ten minutes with
  these changes (three of five runs passed, made before (6)), 53 to 232 s or a failure without (three of four).
- Alibaba's Qwen4-35B-A3B runs in Locals, text only (`models/qwen4_moe.py`, `qwen4_fast.py`,
  `python -m locals.convert_qwen4`; no mlx-lm release has the model). 40 layers over four residual streams joined by
  hyper-connections: 30 gated delta layers and 10 of sparse attention whose indexer picks the 512 groups of four
  keys a query reads, 8 of 256 experts a token and a shared one, a table of 160 million n-gram embeddings read at
  one layer, and a head that drafts tokens. The converter downloads the 113.6 GB release a file at a time and
  writes a 38 GB build a 24 GB Mac runs: 17.5 GB of weights (experts 3-bit, their down projections 4-bit in the
  layers mlx-lm's mixed_3_4 recipe gives more bits, the embedding, output layer, routers and hyper-connections
  8-bit, the rest 4-bit) and the n-gram table as 20.5 GB of int8 rows that stay on the SSD (16 rows a token, read
  on the CPU). A token's step is kernels of its own (hyper-connections, router and experts, gated delta, attention's
  heads and the indexer's pick past 2,048 tokens), each layer handed to the GPU as it is built; rows are batched,
  merged and taken back as any model's. The drafting head is the engine's draft model for a request alone, as
  Inkling 2's (`LOCALS_QWEN4_DRAFT=0`: without it). On an M4 Pro with 24 GB, through the server, 128 tokens each at
  temperature 0, for 1, 2, 4 and 8 requests at once: 73, 115, 133 to 141 and 165 tokens/s, where mlx-lm's generator
  on the same build and the model's plain modules gives 33, 58, 83 and 103. A request alone with the head, 200
  tokens: code 80 tokens/s (70 without), JSON 91 (79), prose 73 (71). Prompts are read at 690 tokens/s under 2,048
  tokens. Every engine change is for Qwen4 alone: the gated delta kernel's sigmoid gate (`SG`, off for Qwen3.5),
  `experts_down(raw=)`, and Qwen4 is neither routed to the small-batch kernels nor tuned (tuning beside 16 GB of
  weights left a 24 GB Mac 13% of its memory). Not done: the vision tower, and a number-by-number comparison with
  transformers' code (the model is written from it; checked here are its parts against NumPy, fused against plain
  modules in float32, and the build's answers). [Its numbers](docs/benchmarks/README.md#14-alibabas-qwen4-35b-a3b-m4-pro-24-gb).
- Inkling 2: a reply the token limit ended at a message's header (`<|message_model|>`) is empty, where the marker was
  its content under a finish of `length`: a request with a `max_tokens` of 1, which some agent harnesses send to keep
  their prompt cache warm, or a reply cut right after its reasoning. The header comes off a reply's text with or
  without its content marker (`Inkling.split`).
- Qwenputer: a call written again right after the computer answered it with an error gets no run, and its error says
  what to change (`CalcController._again`): for `calc`'s `/` with a decimal in it, how to write the decimal as a
  fraction ("write 0.4 as 2/5"), and the time after, to work it out without the computer. With thinking on, the model
  wrote such a calc call 30 times at temperature 0, its error a bare "error" each time, until the server's loop guard
  ended the reply with no answer (issue #12).
- Inkling 2 Mini's passes of several tokens (a draft, a forced span) past 1,024 tokens of context go through MLX's
  attention kernel in the eight global visits, as a one-token step does, 4 queries a call (`inkling.attend_past`,
  passes of up to 16 tokens). They went through the reference's attention, which turns every key to float32 and
  transposes them at each visit: 8.0 ms a visit at 32k keys whatever the pass held, where a step takes 1.2, so a
  6-token pass paid 64 ms for those visits where six steps pay 58, and more the longer the conversation. A
  visit of a 6-token pass on an M4 Pro: 2.0 to 1.0 ms at 8k keys, 8.0 to 2.8 at 32k, 14.2 to 5.0 at 64k; of a
  16-token pass 8.5 to 6.6 at 32k. The kernel takes one sink a head, so each query's row of the mask has its sink
  less the call's first query's taken off. In float32 the same attention to 1e-6; in bfloat16 the mask is rounded
  once more than a step's (0.9% of the output on random scores, where the bias's own rounding is 1.1%); on the
  build, 580 of 592 greedy tokens are those of one-token steps after 6k tokens, 579 with the reference's pass. A
  coding agent's turns replayed at 27k to 64k tokens: 25.3 to 29.6 tokens/s after the first token over four turns,
  two runs each (one of the eight no faster). `LOCALS_INKLING_PAST=0`: as before.
- `python -m locals.convert_inkling --adapter FILE.gguf --out DIR` makes an Inkling 2 Mini build with a direction
  adapter applied, beside the build it is applied to (`--base`; its weight files are linked, the new build is 0.7 GB
  of its own). A direction adapter is a rank-1 LoRA on every layer's attention output and experts' output and on
  the embedding whose B is one unit direction a layer and whose A is minus that direction times the weights: the
  layer's output without its part along the direction. AtomicChat's Inkling-2-Mini-Uncensored-LoRA is one (its A is
  minus the direction times this build's own 8-bit attention weights to a cosine of 0.99997). Attention's output
  weights and the embedding are written again without the direction at their 8 bits (1% of it left, their
  rounding); the experts stay 4-bit as released and their summed output is cleared of it as the model runs, in the
  kernel that sums them (`inkling.combine`, `inkling2_loop.without`). On an M4 Pro, after the first token, against
  the build without it: a file written through a tool 70.9 tokens/s (73.7), a new file 60.6 (57.2), prose 34.7
  (35.1). An adapter of another shape is refused, and so is an `--out` that is the base build's folder or holds
  files of its own where the base's are linked. What the adapter does to the model's answers was not measured
  here; its makers report MMLU 79.15% against 80.65%.
- Inkling 2 Mini keeps a long conversation's prefix on the SSD too (Inkling 2 only; the disk cache kept system
  prompts alone): the state at the start of the last message, every 2,048 tokens read past the last one saved
  (`disk_checkpoint_tokens`), back into the prompt cache as a conversation's checkpoint when a request starts with
  it and the memory holds less. The prompt cache has room for two or three such states beside the weights on a 24 GB
  Mac, and one that fell out of it, or a restarted server, read the conversation again at 300 tokens/s. A 7k-token
  conversation after a restart, on an M4 Pro: the first token after 0.5 to 0.8 s where it took 22; saving it took
  0.2 s of the first reading, and 0.48 GB of the disk cache's 4 (`LOCALS_DISK_CACHE_GB`). The idea is oMLX's cold
  tier (github.com/jundot/omlx), on the checkpoints Locals already makes. A 32k-token conversation's state is 1.4
  GB, more than the 1.25 GB prompt cache holds, so it is the request's own cache straight from the disk
  (`DiskPromptCache.load`): its requests answered after 142 to 154 s each, every one reading it all again (226
  tokens/s at that length), and answer after 1.0 to 1.2 s once it is saved. A 96k-token prompt is refused at once
  on a 24 GB Mac, where 64,512 tokens fit beside the weights; the docs have the table by length.
- `python -m locals.convert_inkling` downloads only what the release's folder lacks: `--draft-only` gets the draft
  model's 0.64 GB alone (a folder from a build without it has no `mtp.safetensors`, and one deleted after the build
  had the whole 19.5 GB downloaded again), and a build made again gets the draft model's file.
- Inkling 2 Mini over long conversations, on a 24 GB Mac. A request that went on from a cached 6,666-token prefix
  with 40 tokens to read was given room to read 2,048, and the prompt cache was emptied for it, the prefix the next
  request went on from included: every other request of a 7k-token conversation read it again, 21 s. Three causes:
  - A prompt read up to a checkpoint went in chunks of 2,048 tokens whatever chunk the model sets (`_run`; Inkling
    sets 512 for what a pass holds: 1.0 GB against 2.9).
  - A read was recorded under its chunk's size, not under the tokens it read (`_note_read`), so a prompt's last 40
    tokens stood for a whole chunk.
  - Room was kept for the largest read seen. A model may say that its passes hold memory by their size
    (`read_room_by_size`: Inkling's are evaluated a visit at a time) and is then given the room of the nearest
    recorded size, for the tokens the prompt cache does not have (`_read_bytes`, `_make_room`).

  With them the cache keeps what it is for, and fills: 2.4 GB, 6% of the Mac's memory free and 3 GB in swap after a
  7k-token conversation. Where the weights leave the engine under 5 GB, Inkling asks for a prompt cache of 1.25 GB
  (`prompt_cache_bytes`; `--cache-gb` sets another): 12% free, and the third request of that conversation starts
  after 0.6 s where it took 21.
- Inkling 2 Mini's draft model against none, a request alone after 0.9k, 3k and 7k tokens of conversation (a file
  read in an earlier turn; tokens/s after the first, an M4 Pro): thinking about the code 37.5 to 55.8, 34.4 to 45.6
  and 37.3 to 64.8; the function written out again 50.9 to 62.2, 54.2 to 59.6 and 55.6 to 58.0; an edit through a
  tool 39.1 to 65.5 at 0.9k and 36.2 to 61.5 at 7k; a 900-token file written through a tool 44.0 to 59.9 at 0.9k and
  42.0 to 69.9 at 3k. Replies with and without it part where a pass rounds otherwise, so some cases are not the same
  text and are left out. Timed in the engine's loop, a pass with a draft is about 38 + 7.3 n ms and the draft
  model's draft 12 ms, where the rules that decide when to draft count 25 + 6 n and 7: set by the timed numbers
  they measured worse in the one run made, on a Mac short of memory at the time, so they are as they were.
- An agent on Inkling 2 Mini reads each prompt token once. Three things had tokens read again:
  - Typed tool calls wrote a call's arguments in the schema's order. The model's template writes an earlier turn's
    sorted by name (`dictsort`), and the model, left to itself, writes them sorted too (`content` before `path`): a
    finished reply was not what the next request held in its place, and every step of an agent read its step before
    again. `formats.Inkling.typed_call` sorts them.
  - Clients send a turn with calls back without its reasoning, and the template writes an earlier turn's. The
    server writes such a turn from the reply it kept (`formats.Inkling.restore`: the reasoning, the text to the
    character, the arguments in the reply's own nesting) as long as the client's calls are the reply's.
  - Requests asked at once with one prompt, as the versions `locals run` makes of a part, each read it. On Inkling 2
    (other models admit requests as before) the engine reads once to where a waiting request's prompt parts from this one's and keeps that for it (the two longest such
    prefixes, from 64 tokens on), and a "user" checkpoint within 32 tokens of the prefix a request was found is not
    copied again.

  `locals run`'s two-file task (4 slots, 2 versions, an M4 Pro): 4,755 prompt tokens read where the server's cache
  had none became 1,100 to 1,600 (21 s of reading became 6 to 8), and the task 34 to 40 s from 49 to 50.
- Inkling 2 Mini reads prompts faster. A prompt chunk's attention weights come from one kernel (`inkling.soft`: the
  bias by distance, the mask and the softmax with its sink in one pass over the scores, six arrays of the scores'
  size as MLX operations); a sliding layer scores a block of queries against the keys that block sees
  (`inkling2_loop.QUERY_BLOCK`) where it scored every query against the window and the whole chunk; a pass of 128
  tokens or more is evaluated a visit at a time (`EVAL_TOKENS`: a 256-token chunk held 1.14 GB of arrays at once and
  holds 0.50, one of 512 holds 0.99 where it held 1.97); and chunks are 512 tokens (`inkling.PREFILL_CHUNK`, 256
  before). Time to the first token with nothing cached, an M4 Pro: 1,471 tokens 5.35 to 4.66 s, 3,471 tokens 13.2
  to 11.2 s, 6,997 tokens 28.1 to 23.3 s (249 to 301 tokens/s). Tried and left out: the step's attention kernel for
  a chunk's sliding layers (a threadgroup of 1,024 threads a query: 1,096 ms a 256-token chunk against 959).
- Locals needs mlx-lm 0.32.2 or later: Inkling 2's build keeps its experts in NVFP4 with a scale per expert, which
  mlx-lm 0.32.0 could not load. The README says how to install it and make its build.
- Thinking Machines' Inkling 2 Mini (`thinkingmachines/Inkling-2-Mini`, a looped mixture of experts: 24 layers of
  weights, 48 layer visits a token, 26.4B parameters) runs on Locals. `python -m locals.convert_inkling` makes its build
  for a 24 GB Mac from the release (15.6 GB: the experts of layers 0 to 19 as released, NVFP4, bit for bit; those of
  layers 20 to 23 from MXFP8 to NVFP4 with the scale of each block that loses least; attention's projections, the
  embedding and the output layer 8-bit; text only). `models/inkling2_loop.py` is the reference computation (what
  ml-explore/mlx-lm#2086 computes, under its parameter names); `inkling.py` takes a token's step in six kernels a
  visit where the reference makes about 125 MLX operations. An M4 Pro, one request: 18.5 tokens/s on the reference
  path, 34 with the kernels (29.5 ms a token, 21 of them weight reads at the memory's speed); 42 with two requests at
  once, 55 with four. `locals run` works on it (its tool calls, its reasoning and its text are messages of their own:
  `formats.Inkling`; thinking off is its least reasoning effort).
- Measured and left out for Inkling 2 Mini: attention's projections at 4 bits (the same next token as the 8-bit build
  79% of the time on 1024 tokens, the text's perplexity from 18.5 to 24.8, for under 2 ms a token); the output layer
  at 4 bits (96.4%, 1 ms).
- A grammar may write Inkling's message markers as the tokens they are (`vocab.FORMAT_TOKENS`). Spelled letter by
  letter, as a special token otherwise is, the model answered a tool's result by calling the tool again.
- A span the grammar forces is fed with Inkling's message markers as the tokens they are, though its tokenizer marks
  them special (`forced.ForcedPlanner` with `vocab.INKLING_TOKENS`; it split only the added tokens that are not
  special). A forced
  `<|message_model|>` went to Inkling as `<`, `|`, `message`, ..., after which the model no longer saw the start of
  a message: it wrote its tool call two or three times (the server cut the turn as a repeated call: 139 tokens for a
  call of 58) or lost the thread after a tool's result. Other models' special tokens are split as before.
- Inkling 2 Mini for agents, on an M4 Pro: prompts are read in chunks of 256 tokens (270 tokens/s; 150 in the
  engine's 1,024, 190 in 64); a request alone gets its forced spans in one pass and drafts of what followed the same
  three tokens before (its windows and convolutions go back to the last token kept: `inkling.rewind`), a pass over
  2 to 16 tokens in the same kernels as a step (45 ms for 2, 79 for 5, where a step is 30), drafts only as wide as
  their recent acceptance pays for (a drafted token costs 0.4 of a step here, kept or not); and the server keeps a
  prompt's prefixes from 192 tokens instead of 1,024 (`checkpoint_tokens`), so `locals run`'s agents, whose prompts
  are 900 to 1,100 tokens, start each step from the last one: a two-file task with four agents went from 63 s to 43.
  After the first token a request with tools runs at 38 to 46 tokens/s; a tool set's grammar takes 4 to 5 s the first
  time (its token table is 1.2 to 1.8 GB over 201,024 tokens, and the cache of compiled grammars holds one).
- Inkling 2 Mini's experts are read once for the rows that share them (`locals/inkling_experts.py`, for up to 32
  rows of a step or a pass). MLX's `gather_qmm` runs one matrix-vector product a (token, expert) pair, and at 4 bits
  that is bound by the arithmetic of unpacking a weight (8 operations a weight, 6 of them the unpacking), so an
  expert costs the same for every token routed to it. `slots` groups a pass's pairs by expert on the GPU and `xmm`
  unpacks each weight word once for two tokens' dot products, with the softcapped SwiGLU applied as the gate/up
  product is written (MLX's bits). Consecutive tokens of a text share experts (4 use 19 of their 32, 8 use 29 of
  64) and so do different requests' rows: the experts of an 8-token pass 59 to 41 ms, of a 4-token pass 33.5 to
  23.7, of one token 10.3 to 9.7; a pass of n tokens of one text about 25 + 6 n ms (it was 20 + 12 n), in kernels
  up to 32 tokens (`inkling.SEQ_MAX`, 16 before). Requests at once on an M4 Pro: four 71.6 to 79.4 tokens/s, eight
  79.5 to 94.6. `LOCALS_INKLING_XMM=0` is MLX's gather.
- Lookup drafts on a model whose drafted tokens cost (Inkling 2): as long as the recent drafts that got that far kept
  their i-th token more often than it costs, past that twice the longest one kept whole (2, 4, 8 ... 31 tokens over a
  long copy), under grammars too (they were off there). Where a request has lookup drafts and the draft model, it
  takes the one whose recent tries gained more steps (`hybrid_batch._draft_gain`) and tries the other one time in 16.
  After the first token, on an M4 Pro, with both: a file written through a tool 75.6 tokens/s (36.9 without drafts,
  17 on stock MLX), a new file through a tool 59.6 (37.4), an edit through a tool 50 to 53 (46), code 40.3 (37.6),
  prose 36.0 (37.4). (A "plain reply that copies from its prompt", 56.4 against 48.8, stood here: that request asked
  for a tool it was not given, and the reply was a call of no tool and then one argument over and over. The drafts
  were of that loop. Real copies are in the entry on long conversations.)
- Inkling 2 Mini's draft model (the release's `mtp.safetensors`, "DSpark": three layers that draft up to 7 tokens in
  one small pass) for a request alone: `locals/inkling_draft.py`, a part of the build (`python -m
  locals.convert_inkling --draft-only` adds its 0.64 GB to a build already made; `LOCALS_INKLING_DRAFT=0` runs without
  it). Its context is what the target's stream held entering three visits and at its output, for every token read:
  the target's passes put that into three caches after its own, so prompt caches, checkpoints and rewinds carry them
  (with the whole prompt in its context the target keeps 6.2 of its 7 tokens of a tool call that writes a file, 2.8
  with the reply alone). The engine tries its tokens as far as it is sure of them (probability over 0.8), under the
  request's grammar, in the pass that verifies lookup drafts, and sets it aside for a while when its tries lose
  (`hybrid_batch._model_draft_seen`). On an M4 Pro, after the first token: a file written through a tool 36.9 to
  63.5 tokens/s (479 of 498 drafted tokens kept), a new file through a tool 37.4 to 51.4, code in a plain reply 37.6
  to 39.1; prose 37.4 to 35.9 (its drafts seldom pay, and a step now also feeds the draft caches). Requests at once
  are as before (four: 72.8 and 73.4 tokens/s): drafts are for a request alone. A request's usage says what the draft
  model did (`locals.drafts.model`: kept, drafted, passes, tries, unsure, pauses).
- Inkling 2 Mini's grammars are walked (`walk_constraints`, a model's own choice of the server's `--walk`;
  `LOCALS_WALK=0` for the tables): the mask comes from the automaton each step, so a set of tools costs no token
  table (1.3 GB on the host and 0.4 on the GPU before), and its automaton is made in a thread of its own, not in the
  batch loop (other models' walked grammars are made in the batch loop, as before). A walked grammar's forced spans still go in one pass for a request alone (`hybrid_batch._solo_ok`,
  Inkling only), and its tool calls are typed without `--typed-tools` (`formats.Inkling.typed_call`;
  `LOCALS_TYPED_TOOLS=0` for any JSON object): the tool's parameters sorted by name, the required ones
  there, each value of its type, the JSON's name the header's. The first request with a set of tools answers after
  2.0 s where it took 6.6 (733-token prompt, M4 Pro), a call of 75 tokens has 25 forced where it had 18, and
  requests with tools run at 45 to 52 tokens/s after the first token (38 to 46). `locals run`'s two-file task with
  4 slots: 55 s and 15% of memory free at the end, where the tables took 61 s and left 11%.
- Inkling 2 Mini's attention kernel takes the three query heads of a key/value head in one threadgroup, so a
  window's keys and values are read once instead of three times: 5.1 to 3.7 ms of a step for one request, 26.8 to
  11.3 for eight. Requests at once on an M4 Pro, each writing 320 tokens: 35 tokens/s for one, 54 for two, 73 for
  four, 81 for eight (the experts are 8 ms a row and step: each row reads its own).
- On Inkling 2 Mini a request's admission counts the state its checkpoints copy besides the keys and values
  (`hybrid_batch._copies_state`, in `_fits` and `_make_room`): its sliding windows and convolution states, 160 MB a
  copy, which four agents with three checkpoints each held uncounted (an M4 Pro with 24 GB went to 6% free). Other
  models count their copies as before.
- On Inkling 2 Mini the server's line for a request says how many drafted tokens were kept (`drafts 97/105 in 90
  passes`), and its usage has them (`locals.drafts`).
- `Engine` (`locals chat --local`) reads prompts in a model's own chunk where it has one.

- On a busy Mac, a prompt chunk now and then went into a copy of the cache's key and value buffers instead of the
  buffers themselves: MLX writes into a buffer only when nothing else holds it, and the GPU's command buffers of the
  chunk before let go of theirs a moment after it was done (later while the CPU is busy). Each copy was a whole buffer,
  and a chunk the GPU then dropped could not be read again from where it began. Each chunk now waits for them first
  (about 30 µs; prompt reading is as fast).
- Qwenputer's first start, without its authors' package, gives the command that installs it where Locals is: with
  Locals installed by `uv tool install` (or the install script), `uv tool install ... --with "chipformer @ ..."`,
  since pip does not reach uv's environment; otherwise `pip install`. The Qwenputer docs give both.

## 0.2.2 (2026-11-04)

- **Qwenputer**, in two versions (`--model qwenputer` and `--model qwenputer-cpu`: divagr1925/Qwen3.5-4B-Qwenputer):
  Qwen3.5-4B with a RISC-V computer compiled into 11 layers before Qwen's own, which runs the model's `calc` tool
  exactly (integers and fractions of up to 62 digits). Qwen's 32 layers are Qwen3.5-4B's own weights and run as that
  model does. The computer is made once from the 18.8 GB checkpoint into a 123 MB pack (`~/.locals/qwenputer`);
  loading its firmware needs the authors' package (`docs/qwenputer`). A calc exchange the model runs before its
  answer comes back as `reasoning_content`. The computer reads and writes only the rows of its recurrent state a token
  touches (one written, at most two read, of 128) and makes every token of a run itself, nothing drafted: on a CPU
  performance core, in C built with the Mac's clang (3,300 trace tokens/s on an M2 Pro, where MLX operations one
  token at a time made 142), or else stepped on the GPU. A reply that calls calc stays in the batch, parked, while the
  run is made, and a finished reply's slot is taken in place by the next request. Every value equals transformers'
  layers, and every run the reference machine's.
  - `qwenputer` runs calc alone, on the authors' firmware: 60 arithmetic questions, 59 right at 155 tokens/s in total 8 at a time (Qwen3.5-4B: 5).
  - `qwenputer-cpu`'s computer also does work a client's tools would do on the Mac's CPU, slower: a toolbox of 60
    tools (counting, lengths, reversing, sorting, dates and weekdays, bases; and in C, compiled for the computer and
    checked against Python's own: JSON, tables, versions and lists, logic and regular expressions, statistics, money,
    primes, units, numerals, text, times, check digits, hashes, notes, and a small Python, `run_python`, within 1,250
    steps), offered to a request whose question asks for them; a call of up to about 1,000 tokens goes to it in parts.
    It checks each call of the client's tools against its schema before the client gets it (a wrong one goes back to
    the model), and each long number the answer copies from its results. 80 toolbox questions: 80 right in 59 s, against
    38 for `qwenputer` and for Qwen3.5-4B, and 197 s for Qwen3.5-4B with the same tools run by the client; 45 of the C
    tools' kinds: 40 right, Qwen3.5-4B 31; 60 arithmetic questions: 60 right at 107 tokens/s (151 without its copy
    checks).
- **A request's handler hears at once that its job is done**: the reply was written at the handler's next look at its
  queue, up to 0.25 s later.
- **A conversation's next turn no longer restarts the engine** when its first prompt chunk is marked: the turn read
  the previous reply's keys and values, strided views, and the engine dropped its prompt cache and read the turn
  from its start.
- **A downloaded model's context length is read from the cache**: the server asked Hugging Face for the model's
  `config.json` on every start, and when the model's repository had a newer revision, the cache's `refs/main` moved
  to it, without the weights: the model counted as not downloaded, the next start downloaded it again, and an
  offline start failed.
- `LOCALS_DISK_CACHE_GB` that is not a number is a warning again (4 GB), not a model that does not load.
- **Liquid's LFM3** (`--model lfm3`: LiquidAI/LFM3-1.7B-MLX-4bit, 1.0 GB). No mlx-lm release has LFM3 yet, so its code
  ships with Locals (`locals/models/lfm3.py`): LFM2's gated convolutions, 7 wide, and attention over a 256-token window
  or the whole context, with a sigmoid gate on each head, q/k norms, RoPE on half of each full-attention head's
  frequencies, and sandwich norms. It computes what Liquid's PyTorch code does (float32 logits within 0.001 on a
  759-token prompt; the same 40 greedy tokens through the cache). On an M2 Pro with 16 GB (`locals bench`), 620
  tokens/s for eight requests at once where mlx-lm, running the same code, gives 207; 153 for one where it gives 143.
  Only 6 of its 24 layers keep every token's keys and values (12 KB a token): on the 16 GB M2 Pro a 245,547-token
  request was read in 10.5 minutes, the one fact hidden in it found, with 4.9 GB of GPU memory at the peak.
  It thinks by default, as its template does (`"reasoning_effort": "none"` or `enable_thinking: false` turn it off):
  in the end-to-end suite (eight agent tools, 18 coding tasks, an M2 Pro) it finished 15 thinking and 10 not, and six
  OpenCode agents at once finished 6 and 3; with thinking off it reasoned in its answers instead.
- With thinking off, LFM3 still opened a think block of its own, or reasoned, closed a block it never opened and gave
  its answer twice (4 of 11 replies of the 4-bit build). For a chat template like LFM3's (`<think></think>` closed
  empty), a reply with thinking off is now kept from think tags by its grammar, for about 1% of the writing speed;
  other models' replies are as before. LFM3's calls are Qwen3.5's form with two newlines between calls, and the
  grammar now writes them as its template does.
- With thinking on, a chat template's `preserve_thinking` switch (LFM3's, LFM2.5's) is turned on unless the client
  sets it: earlier replies keep their reasoning as written, so the conversation stays a prefix of the cache. Claude
  Code on LFM3 (thinking on, its tool results followed by text, a user message to the template) read the conversation
  again from its first reply at every step: 55% of prompt tokens cached and a rename past 15 minutes, now 95% and 86 s.
- A prompt chunk the GPU drops is read again from where it began, instead of the request from its start. macOS ends a
  Metal command buffer that holds the GPU while the display needs it ("Internal Error (0000000e)", which MLX leaves to
  the OS): 10 minutes into a 245,547-token prompt, the request was read again from its start (19 minutes in all). The
  caches go back to where the chunk began, and it is read again after a pause, in half the tokens.
- Loading a model whose config.json names its own Python code for transformers (LFM3) no longer stops at
  transformers' question whether to run it (in a terminal, 15 seconds before it went on without).

- One request on a model with sliding-window layers (Flint) no longer waits for the GPU after every token: the
  check before a forced span's one-pass step read the layers' padding from the GPU each token, 35 reads that waited
  for the step in flight. It now reads it once, only where a span is about to go in one pass. On an M5 Pro, Flint
  wrote 89 tokens/s for one request with the check and 138 without it (mlx-lm: 101).
- OpenCode 2 works with Locals as OpenCode 1 does. `locals code` opened OpenCode 2's interface with `-m`, which it
  rejects ("Unrecognized flag: -m"); the model (and the agent `--agent` names) now goes in OPENCODE_CONFIG_CONTENT,
  which wins over a project's own opencode.json, and OpenCode's server runs for that launch (`--standalone`)
  instead of its shared background service. `locals swarm`, `locals solve` and `locals solve --plan` speak OpenCode
  2's server API (sessions, prompts and waits, interrupts, permission replies), and read its messages as version 1's.
  The agents are not given OpenCode 2's web search and code mode tools. Tested with OpenCode 1.18.32 and 2.1.2.
- **Recursive's Flint** (`--model flint`: mlx-community/flint-mixed-3-4bit, 17.8 GB, a 24 GB Mac and up). The model's
  code ships with Locals (mlx-lm has it only in an unreleased pull request), its tool calls have their own format
  (`<tool_call>NAME<arg_key>...</arg_key><arg_value>...</arg_value></tool_call>`; it was taken for the hermes form,
  whose grammar held Flint to JSON calls), and its reasoning, which it opens itself, comes back as reasoning. Kernels
  for its router, experts and q/k norms: on an M4 Pro with 24 GB, 117 tokens/s for one request where mlx-lm gives 85,
  319 for eight at once where it gives 202; prompts are read 7 to 12% faster than mlx-lm reads them from 4,096 tokens
  (docs/benchmarks, section 11).
- On a Mac with the memory for a model but macOS's default GPU limit below what it needs (Flint on 24 GB), the memory
  check says how to raise the limit (`sudo sysctl iogpu.wired_limit_mb=...`) instead of only naming a smaller model.
- Flint's matrix products tuned to MLX's own kernel skip Locals's routing: 4 us of Python a call, 0.8 ms of a
  one-token step.
- Decode rows and a prompt chunk in one pass for Flint too: replies streaming while an 8,000-token prompt is read
  stall for at most 2.8 s instead of 9.7.
- The projections `locals.patch` fuses away from Flint no longer stay in MLX's buffer cache (2.5 GB, which a 24 GB
  Mac swapped for).
- `LOCALS_KV_BITS=8`: Flint's full-attention keys and values in 8 bits, as its config asks, read by a kernel of
  their own on the GPU's matrix units with Flint's attention sinks; a 24 GB Mac takes 67,584-token requests instead
  of about 35,800, for 4 to 13% of the writing speed.
- `--typed-tools` types Flint's tool calls too: the grammar writes each call's parameter names in the schema's order,
  required ones present, values of their types. On 12 OpenCode-like tasks Flint broke 4 of 12 greedy calls and 11 of
  39 sampled ones without it (`path` for `filePath`, `bash` without its `description`), none with it.
- One request alone gets its forced spans in one pass over Flint's sliding-window and 8-bit caches too: those
  caches cannot be rewound, which drafts need and forced spans do not. Flint's typed calls take 10%
  fewer passes (about the same time: a pass of several tokens reads each token's experts).
- Flint's expert kernels no longer end a command buffer each: MLX ends one once its inputs pass 50 MB, counted at
  their whole size, and the kernels were handed a layer's whole expert tensors (350 MB). Handed one-expert views of
  the same buffers, a one-token step takes 8.75 ms instead of 10.2: 115 tokens/s for one request instead of 102, and
  8 to 9% more after long prompts.
- Flint's sliding-window layers read a prompt chunk in bands of 512 queries against the keys their window reaches,
  instead of the whole chunk under a mask: prompts 11% faster from 4,096 tokens (844 tokens/s instead of 760 at 4k,
  560 instead of 504 at 32k), the same logits.
- Flint reads prompts in 2,048-token chunks to about 30k tokens (a model's `prefill_chunk_tokens` and
  `prefill_scores`, set where its attention holds no chunk's scores): a 30k prompt's first token after 54 s instead
  of 58, a 60k one with `LOCALS_KV_BITS=8` after 159 s instead of 177.
- Flint's full-attention layers attend without the batch caches' mask when no row is padded (all true, and 40% of
  MLX's attention at 30k keys): after a 30k-token prompt Flint writes 63.7 tokens/s instead of 55.9, after 13k 74.5
  instead of 70.1.
- Flint's expert kernels take experts of 2, 3, 4, 5, 6 and 8 bits (mlx-lm's mixed recipes put some layers at 6), and
  its router kernel names real experts even for a row of NaN logits. A Flint request alone gets its forced spans in
  one pass once it is no longer left-padded.
- Flint's passes of 5 to 8 tokens (a typed tool call's forced spans) are padded to 9 queries in its attention:
  MLX's attention takes a path twice as slow from 5 to 8 queries (2.1 ms a full layer at 8k keys for 8, 1.2 for 9).
- Flint's expert kernels read an expert once for every row of a batch that chose it, the same outputs bit for bit:
  284 tokens/s at 8 requests at once instead of 265, 313 at 16 instead of 288 (305 instead of 281 through the server).
- Flint with several requests at once, the same tokens: from 4 rows the expert kernels, bound by their arithmetic as
  much as by the weights they read, convert each input chunk once for several weight rows and turn 3-bit values into
  floats without an int-to-float conversion; the expert choice also orders the experts' rows (no sort kernel), and
  each layer's residual adds and next norm are inside its kernels (an add and RMS norm kernel laid out as MLX's,
  the same bits). 305 tokens/s at 8 at once instead of 284, 225 at 4 instead of 212, 340 at 16 instead of 313.
- A kernel family for Flint's matmuls of up to 16 rows, `fragq`: the weights go into the GPU's matrix units as
  1 + q/16 in the activations' 16-bit type (two by one shift, mask and or), the scale and bias per group on a float
  accumulator, a quarter of the matrix product's arithmetic spent on dequantizing instead of a half. The tuner times
  Flint's layers in a chain of calls that wait on each other, as a model runs them (back to back without waiting it
  chose kernels that made Flint 2% slower), and times again its shapes timed before the family. Flint's layers have
  tuning entries of their own (`…xbfloat16flint`): every other model's layers, of the same shapes too, keep their
  kernels, timings and choices. Flint: 317 tokens/s at 8 at once instead
  of 302, 352 at 16 instead of 339, 227 at 4 instead of 224; through the server, 305 at 8 clients.
- Recursive's own 4-bit build of Flint (RecursiveSI/flint-int4, 22.6 GB) runs on a 16 GB Mac: the GPU holds its
  weights without the experts (1.2 GB) and slots for recently used experts (40% of GPU memory), and the rest are
  read from the weight files as tokens need them (locals/models/flint_streamed.py, which loads that build on any
  Mac; mlx-community's builds load whole as before). On the M2 Pro: about 6 tokens per second, a 6,000-token prompt
  read in 19 s, and OpenCode fixed a bug in a small project with it.
- Flint's decode passes run its MoE blocks in Metal kernels of their own: the layer's router and the routers that
  guess the next layers' experts in one product and one selection (0.27 ms of a layer's GPU time became 0.04),
  and the routed and shared experts in two kernels instead of about fourteen; the experts already on the GPU are
  computed while the others are read. Without reads a token takes 31 ms instead of 40.
- Where Flint's layers mostly find their experts on the GPU, a decode step asks the host only when one is missing:
  each layer looks its experts up on the GPU, and the step runs windows of layers at once, resuming after a layer
  that missed one (its later layers' KV caches restored). With every expert on the GPU, a token takes 20 ms
  instead of 31 (50 tokens per second on the M2 Pro). Steps switch to it when 90% of the layers find their
  experts (LOCALS_FLINT_OPTIMISTIC: auto, always, 0).
- Flint reads a prompt's layers into two reused buffers, the next layer while the GPU computes this one, and copies
  the experts already on the GPU instead of reading them: a 1,024-token pass after some decoding, 5.4 s instead of
  6.9. Its GPU memory holds the files' bytes in every compute dtype, converted on the GPU when used.
- On M1 and M2 Flint computes in float16: its one value past float16's range (an expert's SwiGLU product in layer
  46, about 68,000) is taken in float32 and scaled by a power of 2. It is closer to a float32 run than bfloat16
  (logit error median 0.77 against 2.0) and a 4,096-token prompt pass takes 8.0 s instead of 10.1. A model that
  keeps its values in float16's range says so (``float16_safe``) and skips the runtime's dtype probe.
- A sliding layer of Flint attends over a long pass in blocks of 256 queries, each over the keys its window reaches
  (the same softmax): 11.6 ms a layer over 4,096 tokens instead of 57 with the window as a mask over every key. A
  4,096-token prompt pass takes 6.9 s (10.9 before these changes).
- Flint's results no longer depend on when expert reads end: the second call of a split MoE block sums every
  expert's contribution in the experts' order, taking those of the first call from it (the same bits as one call;
  a float32 sum in another order rounded differently now and then). The layer sets for prompt passes are let go
  after 2 s of decoding without one (0.84 GB) and made again for the next prompt (66 ms).
- `python -m locals.models.pack MODEL` writes an expert-major copy of a streamed model's experts (21.4 GB for
  Flint, in ~/.cache/locals/experts, 34 s on the M2 Pro). Flint's experts are stacked per tensor in its files, nine
  slices of one expert in nine places; from the copy each is one read, scattered into its slot: decoding 10.7
  tokens per second instead of 7.3, a 4,096-token prompt pass 6.3 s instead of 6.7. Used when present.
- LOCALS_EXPERT_RAM_GB: experts Flint evicts from the GPU are kept in memory outside the GPU's share, purgeable
  (macOS takes it back before it would swap), and a later miss copies them back instead of reading the SSD.
- Experts are read the most urgent first, the parts of one expert at once, bypassing macOS's file cache (which
  held the same experts a second time); the slot taken is the least used one (uses counted less as they age), and
  more experts are read ahead the more surely they are guessed. At most four guessed reads run at once
  (LOCALS_EXPERT_GUESS_READS), so a read a layer waits for finds the SSD free: 139 ms a token instead of 156.
  While a layer of Flint waits for its reads, the residual with the shared expert and the experts in slots goes
  through the next layer's norm and router: it names the next layer's experts far better than this layer's
  input (86% of them in its top 6 against 78%), and the next layer's reads ahead are revised (87 -> 83 ms a token).
- Mixture-of-experts models decode several requests at once with each expert read and decoded once a step: the
  step's (token, expert) pairs grouped by expert, one threadgroup per used expert and block of its rows (MLX's
  affine 4-bit and mxfp4). On the M2 Pro with Mellum2.1-12B-A2.5B (64 experts, 8 a token) 16 requests decode at
  187 tokens per second together against 142 with mlx-lm's batch_generate (1.32x), 4 at 131 against 115; one
  request as before (86 against 85.5). From about 5 tokens an expert MLX's sorted kernel fills its tiles and is
  used instead (64 requests: 367 against mlx-lm's 291). LOCALS_MOE_KERNEL=0: MLX's kernels.
- A model can set its own prompt passes (HybridBatchEngine.prefill_tokens).

## 0.2.1 (2026-10-21)

- The installer installs the release from PyPI; run again, it updates to the newest release. `LOCALS_SOURCE` set to
  GitHub's archive installs the main branch.
- The README on PyPI: `uv tool install locals` and `uv tool upgrade locals`.
- `locals menubar` asks for `uv tool install 'locals[menubar]'` when rumps is missing.
- Tested on Python 3.14 too, which a plain `uv tool install locals` picks on a Mac without a newer Python.

## 0.2.0 (2026-10-21)

First public release.

- **Up to 3x faster with many requests at once.** GPU kernels written
  and tuned for the few requests at a time that agents send, float16 on M1 and
  M2, fused layers, and a prompt cache that keeps each agent's conversation:
  271 tokens/s with eight requests at once where mlx-lm gives 87 (an M2 Pro with
  16 GB), and no slower for one request. On an M5 Pro, where mlx-lm is much
  faster, 1.5x with eight to sixteen requests at once. What each part
  contributes is measured in docs/why-faster.
- **Many agents on one task.** `locals run` puts a team of agents on a task, each
  in its own copy of the project, with your tests as the check; the project is
  changed only when they pass.
- **One command for coding agents.** `locals code` opens OpenCode on a local
  model; `locals launch` does the same for Claude Code, OpenHands, Cline, Kilo
  Code, OpenClaw, Hermes Agent, Aider, editor extensions and apps that work with
  Ollama. `locals models` says which model to use for agents.
- **Switching from Ollama, LM Studio, mlx-lm or llama.cpp** in a command or two
  (README, "Coming from"): `locals launch ollama` answers apps set up for
  Ollama and the `ollama` command itself, Ollama's model names work, LM
  Studio's MLX models run where they are, and a GGUF file or an Ollama name
  Locals does not know gets the MLX version of the same model to use.
- **An OpenAI-, Anthropic- and Ollama-compatible server** on MLX, running in the
  background (`locals start`, `locals status`, `locals stop`) or in the menu bar.
  Anthropic's Messages API (`/v1/messages`) is what Claude Code and the Anthropic
  SDK speak; each step of a Claude Code session comes from the prompt cache.
- **Files appear as the agent writes them.** Tool calls stream while the model
  writes them, so an agent writing a file shows it line by line, instead of
  nothing for 10 to 30 seconds and then the whole file at once (Qwen3.5).
- **Tool calls and JSON that always parse**, in each model's own format: Qwen,
  Gemma 4, Llama, Mistral, LFM2.5, MiniCPM5 and Hermes-style models.
- **Models for every Mac.** A default that fits your memory, short names for
  tested models (`qwen`, `gemma`, `lfm`, `minicpm`), any MLX model from Hugging
  Face, and a clear message for models that do not fit or come in the GGUF
  format.
- **Safe defaults.** The server answers only apps on your Mac, and the
  commands of `locals run` and `locals solve` agents can write only inside their
  own copy of the project (and the temporary and cache folders).
- **Long conversations.** A request can be as long as fits in your Mac's
  memory next to the model, instead of a fixed 64k tokens: about 178,000 tokens
  for Qwen3.5-4B on a 16 GB Mac (`--max-context` still sets it). The next turn
  continues from where the previous reply began, so a follow-up question about
  a 138,000-token document starts in 2.4 seconds; it used to read the whole
  conversation again (eight minutes), and agents re-read their last tool result
  on every turn. Four multi-turn conversations at once now take 83% of their
  prompts from memory instead of 28%, and finish 36 turns in four minutes,
  against 23 before.
- **No pause while a long prompt is read.** When a new request with a long
  prompt arrives, the requests already answering keep streaming: their next
  tokens are computed in the same passes over the model as the new prompt,
  instead of waiting for all of it (12 seconds for 8,000 tokens on a 4B model).
  Short prompts are read before long ones: a new agent's first token comes in
  7 seconds instead of 41 while another agent's 30,000-token prompt is read.
- **Works with benchmark tools.** `ignore_eos` and
  `stream_options.include_usage` as vLLM and OpenAI handle them, so InferenceX,
  vLLM's and aiperf's clients measure Locals as they measure other servers.
- **Measures itself on a new Mac.** How prompts are read (MLX's 4-bit kernel or
  a dense one) is timed on each GPU instead of fixed for M2-class chips, and
  `locals tune --report` shows where Locals gains on this Mac: MLX's matrix
  kernels against the chosen ones for each number of requests at once. On
  Qwen3.5, tuning also times the whole model reading prompts with MLX's own
  recurrent-layer op (which has a version for the M5's neural accelerators)
  and keeps it where it is faster. Batches of 8 to 16 requests are computed
  at a larger, faster size where tuning finds one: on an M5 Pro, 12 requests
  at once ran 10-13% faster on a 4B model and 19-20% on a 9B. On the M5, a
  4-bit matrix kernel for its neural accelerators (`nax`) is among the kernels
  tuning chooses from: timed alone, one decode step's matrix products take
  1.6-3.4x less time than with MLX's kernels at 6 to 32 requests. It is
  experimental (whole decode steps are not measured yet); `LOCALS_NAX=0` turns
  it off.
- **Smoother commands.** `locals chat` and `locals generate` use the background
  server instead of loading a second copy of the model, so `--n` works with every
  model; `locals status`, `stop` and `--version` answer in a fraction of a second;
  `locals code --run` shows each step as it happens; `locals` alone shows what it
  can do; the installer no longer needs git.
- **A steadier team of agents.** `locals run` tells you at once when the check
  command cannot run (for example pytest is not installed), instead of failing
  after minutes; a check that already passes before the run guards the result
  instead of ending it after the first file; "fix parser.py" finds
  `src/.../parser.py`; agents that are stopped stop generating at once.
- **Fixed:** sixteen long requests arriving at once no longer run the GPU out
  of memory; a stream that waits for a long prompt no longer sends a line that
  strict clients failed to read; a second command no longer starts a second
  server while the first is still loading the model; OpenCode always runs on the
  local model, even when a project's own settings name another one; a mistyped
  model name is no longer saved as the default; a follow-up message in an agent
  session no longer reads the previous turn again (Qwen3.5 and Gemma 4); pressing
  Esc or Ctrl-C in an agent stops its reply on the server too; with MLX 0.32.4, a
  new user's first task on an M2 no longer fails with "Maximum threads per
  threadgroup"; two OpenCode agents started in the same second no longer fail
  with "database is locked"; an agent that repeats its last call is led to a
  different call (to another tool if it insists), instead of a plan in words or
  a question that ended its task; Aider no
  longer writes a new file named after a sentence of the model's reply;
  several Gemma 4 requests at once with prompts longer than 512 tokens no
  longer get empty or wrong replies; eight or more requests at once no longer
  get "Connection reset by peer" on macOS 27; a model that nearly fills the
  Mac's memory (a 27B on 24 GB) runs several requests at once instead of one at
  a time, without running out of memory with sixteen: each request's own state
  is counted, the room kept for reading a prompt is what reading one took, and
  MLX keeps fewer freed buffers when the model leaves little room;
  several long prompts joining the requests already answering no longer hold
  their memory twice for a moment (three 27k-token prompts took a 4B model on
  a 16 GB Mac past the GPU's memory limit); while a request waits for memory,
  the running ones' growth is still made room for; a long prompt stops being
  read as soon as its client leaves; on a Mac where less than 64k tokens fit
  next to a large model, a longer request gets a context error instead of
  running the GPU out of memory.
- **Fixed, settings and commands:** `locals disconnect` no longer deletes an
  OpenCode provider of your own named "mlx", nor Hermes settings for another
  local server (LM Studio, llama.cpp); OpenClaw configs with commas or colons
  inside strings are read; `locals tune` next to a running server no longer
  erases tuning results (it asks to stop the server first); a model loading in
  `locals serve` is not loaded a second time by another command; a fine-tune
  with the same name as the running model is loaded instead of ignored; a
  server restarted after an upgrade keeps its `--ollama-port`, `--max-context`
  and other options; `locals --port N chat` uses that port; `locals bench` no
  longer leaves a second engine loaded; `locals start` while `locals serve` is
  still fetching the model on the same port waits for it instead of loading
  the model a second time; an agent left running when another command
  switched the server to another model gets a message saying so, where its
  requests were answered by the other model; a kernel shape whose tuning
  stops locals twice is left on MLX's kernel instead of stopping every start.
- **Fixed, APIs:** web pages using the OpenAI SDK can call the server
  (`Authorization` passes the CORS check); request bodies sent in chunks are
  read; Anthropic `stop_sequences` report `stop_sequence`; an Anthropic
  assistant prefill is continued; a file of many identical lines written
  through a tool call is no longer cut; replies stream as they are written
  when no tools are offered (Llama and Mistral formats); errors on the
  Anthropic and Ollama APIs come in their own shapes; the stock engine keeps
  serving after an error; a tool parameter that is a nested model (`$ref`, as
  FastMCP and Pydantic write it) or an optional number arrives as an object or
  a number instead of its JSON text, and a parameter schema written as `true`
  no longer fails the request; a request with a large JSON schema no longer
  pauses every other reply while its grammar is made (31 s for one with
  `maxItems: 50`, now 0.1 s), and one too large to serve is refused in seconds
  with a clear message (it took 214 s with `maxLength: 6000`); a JSON schema
  with `allOf` (a base and an extension, as OpenAPI and zod write them) gets
  one object with all the properties, where the reply was two objects back to
  back and no JSON; an integer stays within its schema's `minimum` and
  `maximum` (a rating from 1 to 5 could come out as 7); a request with tools
  and a `response_format` at once (an OpenAI Agents SDK agent with an output
  type) can call the tools, where the model made their answers up as JSON;
  Qwen can write tool parameters named like `$select`, `größe` or `user id`;
  a JSON schema `pattern` is a search, as JSON Schema says (zod's
  `startsWith("https://")` allowed only `"https://"` itself), and a `format`
  without a regex (Pydantic's `Path`, `SecretStr`) is no longer a 400; LFM2
  calls to tools named like `resolve-library-id` (Context7) are read as calls
  instead of coming back as text.
- **Fixed, safety and steadiness:** `locals run` writes the files it changed
  together or none of them, keeps their line endings, bytes and permissions,
  and a stop during that write lets it finish and says which files changed;
  each `locals solve` attempt works in a clone of its own (an agent's
  `git stash pop` no longer reached your stash), and OpenCode and the checks
  there can write only inside the attempt's copy, also through a link out of
  the project; copies of the project go as soon as they are read, and a
  stopped `solve --plan`, `swarm` or `/n` turn leaves none behind and keeps
  what finished; a system-prompt snapshot whose folder was deleted under a
  running server no longer fails every request in flight; `locals stop`
  during kernel tuning no longer counts as a crash of that kernel; every
  malformed request gets a 4xx answer, and a client that stops reading no
  longer holds a server thread; a reply cut at `--max-tokens` is said, and
  `locals generate --schema` then exits 1; OpenClaw's and OpenCode's configs
  are found where those tools look; the installer uses Python 3.12, the
  version Locals is tested on; a request's own `top_p`, `top_k` and `seed`
  apply to it (they were ignored), so a seeded request alone gives the same
  reply; a server tuning kernels while idle waits while another Locals
  server works, instead of keeping timings taken on a busy GPU; after an MLX
  upgrade, the kernels this Mac timed are timed again; `solve --plan` no
  longer stops its last version when the others gave nothing.
