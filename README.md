<p align="center">
  <img src="https://raw.githubusercontent.com/Generated-Computers/Locals/8404f6b4b32b8070facd0290d157e3ed97777623/docs/assets/logo.png#gh-light-mode-only" alt="Generated Computers" width="80%">
  <img src="https://raw.githubusercontent.com/Generated-Computers/Locals/8404f6b4b32b8070facd0290d157e3ed97777623/docs/assets/logo-dark.png#gh-dark-mode-only" alt="Generated Computers" width="80%">
</p>

<h1 align="center">Locals</h1>

<p align="center">
  <b>Run many AI agents at once on your Mac, up to 3x faster.</b><br>
  A local server made for agents rather than plain chat: tool calls, long
  conversations and many agents working at the same time. For OpenCode,
  OpenHands, Cline, Aider, Claude Code and any OpenAI, Anthropic or Ollama app.
</p>

<p align="center">
  <a href="https://pypi.org/project/locals/"><img src="https://img.shields.io/pypi/v/locals.svg" alt="PyPI"></a>
  <a href="https://github.com/Generated-Computers/Locals/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-blue.svg" alt="License: Apache 2.0"></a>
  <a href="#getting-started"><img src="https://img.shields.io/badge/macOS-Apple%20silicon-lightgrey.svg" alt="macOS on Apple silicon"></a>
</p>

<p align="center">
  <a href="#getting-started"><b>Getting started</b></a> ·
  <a href="#works-with-your-agents"><b>Agents</b></a> ·
  <a href="https://github.com/Generated-Computers/Locals/blob/main/docs/benchmarks/README.md"><b>Benchmarks</b></a> ·
  <a href="#documentation"><b>Documentation</b></a> ·
  <a href="https://arxiv.org/abs/2610.09139"><b>Paper</b></a>
</p>

> **New: Meta's Muse Glimmer 1.5 runs in Locals,** and AtomicChat's uncensored
> version of it. A dense 30-billion-parameter model for agents, released at 4
> bits by Meta itself: Locals' build keeps those trained weights as they are
> (14.8 GB), and the uncensored one is 3 MB beside it. On an M4 Pro with 24 GB:
> 16 tokens/s for one request, as fast as that Mac reads the model's weights
> and the same as stock MLX; 67 tokens/s for eight requests at once, where
> mlx-lm's server writes 15. [How to install it](#muse-glimmer-15).

> **New: Alibaba's Qwen4-35B-A3B runs in Locals.** A 35-billion-parameter
> mixture of experts that reads 3 billion of them a token, with a table of
> n-gram embeddings and a head of its own that drafts tokens. Locals makes a
> build of it that fits a 24 GB Mac: 17.5 GB of weights in memory, while the
> 20.5 GB n-gram table is read from the SSD, and a token's step runs in
> kernels of its own. On an M4 Pro with 24 GB: 73 tokens/s for one request,
> where stock MLX writes 33; 165 tokens/s for eight requests at once (103);
> and its drafting head takes code from 70 to 80 tokens/s and JSON from 79 to
> 91. [How to install it](#qwen4-35b-a3b).

> **New: Thinking Machines' Inkling 2 Mini runs in Locals.** A 26.4-billion-parameter
> mixture of experts whose middle layers loop: 48 layer passes a token from 24
> layers of weights. Locals makes a 16.2 GB build of it, its draft model
> included, that fits a 24 GB Mac (its makers ask for 32 GB), and runs each pass
> in kernels of its own. On an M4 Pro with 24 GB: 76 tokens/s writing a file
> through a tool, where stock MLX writes 17; 95 tokens/s for eight requests at
> once (48); and `locals run` finishes a coding task with four agents at a time
> in 34 to 40 s. [How to install it](#inkling-2-mini).

> **New: Qwenputer runs in Locals.** [Qwenputer](docs/qwenputer/README.md) is
> Qwen3.5-4B with a RISC-V computer compiled into its weights that runs the
> model's `calc` tool exactly. Locals runs that computer in C on the Mac's
> performance cores, 23 times faster than with MLX operations (3,300 against
> 142 of its tokens per second), while Qwen keeps the GPU: 8 calc questions at
> once go through at 155 tokens/s in total, 3.8 times our first version (41),
> with 59 of 60 right (Qwen3.5-4B alone: 5). `--model qwenputer-cpu` also gives
> the computer work a client's tools would do on the CPU (60 tools, call checks,
> a small Python): 80 of 80 toolbox questions right, at 107 tokens/s. M2 Pro, 16 GB.

> **New: Liquid's LFM3 runs in Locals.** LFM3-1.7B is a 1 GB model for agents
> that mixes short convolutions with attention. No mlx-lm release can load it
> yet; Locals ships its code: `locals code ~/my-project --model lfm3`. On a
> 16 GB Mac it read a 245,547-token request in 10.5 minutes and found the one
> fact hidden in it (4.9 GB of GPU memory). With eight agent tools on our
> 18 coding tasks it finished 15, and six OpenCode agents at once all finished
> theirs. On a MacBook Pro with an M2 Pro and 16 GB, tokens per second that all
> requests write together (`locals bench`; mlx-lm runs Locals's LFM3 code):
>
> | Requests at once | mlx-lm | Locals | |
> |---|---|---|---|
> | 1 | 143 | 153 | 1.07x |
> | 4 | 204 | 332 | 1.63x |
> | 8 | 207 | 620 | 2.99x |
> | 16 | 370 | 864 | 2.33x |

> **New: Recursive's Flint runs in Locals.** Flint is a 40-billion-parameter
> mixture of experts that uses 2.5 billion per token. Locals runs it with kernels
> of its own for its router, experts and attention, and in its own tool-call
> format: `locals code ~/my-project --model flint`. On a MacBook Pro with an
> M4 Pro and 24 GB, tokens per second that all requests write together (most
> numbers below are from an M2 Pro with 16 GB):
>
> | Requests at once | mlx-lm | Locals | |
> |---|---|---|---|
> | 1 | 85 | 117 | 1.37x |
> | 4 | 177 | 227 | 1.29x |
> | 8 | 202 | 319 | 1.58x |
> | 16 | 245 | 354 | 1.45x |
>
> Typed tool calls (`--typed-tools`) keep every call to its tool's schema, and
> 8-bit keys and values (`LOCALS_KV_BITS=8`) take requests of 67,584 tokens on a
> 24 GB Mac. Flint needs 24 GB or more. [All the measurements](https://github.com/Generated-Computers/Locals/blob/main/docs/benchmarks/README.md#11-recursives-flint-m4-pro-24-gb).

```bash
curl -LsSf https://raw.githubusercontent.com/Generated-Computers/Locals/main/install.sh | sh
```

Or, if you use [uv](https://docs.astral.sh/uv/), install it from [PyPI](https://pypi.org/project/locals/):

```bash
uv tool install --python 3.12 locals
```

Then, in a new Terminal window:

```bash
locals code ~/my-project
```

That is all. The first time, Locals downloads a model that suits your Mac
(about 3 GB), starts it in the background and opens the OpenCode assistant in
your project. Nothing leaves your computer.

## What it is

<img src="https://raw.githubusercontent.com/Generated-Computers/Locals/8404f6b4b32b8070facd0290d157e3ed97777623/docs/assets/emblem.png" alt="Generated Computers Co." width="35%" align="right">

Locals runs AI models on your own Mac for agents, not for chatting with a raw
model. An agent works differently from a person in a chat. It calls tools, and
every call has to be right. It sends a long prompt that grows a little every
turn. And it rarely works alone: coding assistants run helpers in parallel, and
teams of agents split one task between them. Locals is built for this work, from
the way it computes a batch of requests on your Mac's graphics chip to the way
it writes a tool call, so a team of agents gets its answers up to three times
faster than with the standard way of running models on a Mac.

It works with the coding agents you may already use, such as OpenCode, Cline,
Aider, OpenHands and Claude Code, and with any app or program that talks to
OpenAI, Anthropic or Ollama. Everything stays on your computer.

Locals is built on the paper
[Breaking the Space Barrier and its Application to Language Model Inference](https://arxiv.org/abs/2610.09139)
(Arip Asadulaev, 2026). A JSON format or a tool call can be described as a
graph, and checking a reply against it as finding a path in that graph. The
paper does this in less memory than Savitch's classical bound and turns it into
an inference engine: text the format already decides is written without running
the model, the checks run on the graphics chip, and a format needs about 3 MB of
memory instead of up to 1.5 GB. With it, sixteen tool-calling agents finish 2.5
times sooner than with mlx-lm and llguidance.

## Made for agents

- **Many agents at once.** Requests from every agent are computed together, with
  GPU kernels written for a few requests at a time, so eight agents working at
  once finish in about the time two would need one after the other.
- **Tool calls that always parse.** Replies are written in each model's own
  tool-call format under a grammar applied on the GPU, so an agent can call only
  the tools it offered, every argument arrives in the type its schema asks for,
  and a reply cut off by its length limit still closes its call. Requests for
  JSON follow their schema the same way.
- **Each turn picks up where the last one ended.** Locals keeps every
  conversation between turns, and the long system prompt an agent tool starts
  with (3,000 to 16,000 tokens) on disk across restarts, so an agent's next turn
  reads only what it added: the next turn of a 138,000-token conversation starts
  after 2.4 seconds.
- **Guards made for agents.** A small model can repeat itself or call the same
  tool forever; Locals notices and stops both. A memory guard keeps many agents
  with long prompts from ending in an out-of-memory error, and an agent that
  hangs up frees the server at once.
- **One command per agent tool.** `locals code` opens OpenCode in your project,
  and `locals launch` connects Hermes Agent, OpenClaw, Claude Code, Kilo Code,
  Cline, OpenHands and Aider.
- **A team of agents for bigger tasks.** `locals run` splits a task into parts,
  gives each part to several agents at once, each in its own copy of your
  project, and lets your tests decide.

## Results at a glance

<img align="right" width="48%" alt="Qwen3.5-4B on an M2 Pro with 16 GB. mlx-lm: 61, 82, 87, 87, 157 tokens per second with 1, 2, 4, 8 and 16 requests at once; Locals: 64, 116, 160, 271, 341 (1.0x, 1.4x, 1.8x, 3.1x, 2.2x)." src="https://raw.githubusercontent.com/Generated-Computers/Locals/main/docs/assets/charts/requests-narrow.svg#gh-light-mode-only">
<img align="right" width="48%" alt="Qwen3.5-4B on an M2 Pro with 16 GB. mlx-lm: 61, 82, 87, 87, 157 tokens per second with 1, 2, 4, 8 and 16 requests at once; Locals: 64, 116, 160, 271, 341 (1.0x, 1.4x, 1.8x, 3.1x, 2.2x)." src="https://raw.githubusercontent.com/Generated-Computers/Locals/main/docs/assets/charts/requests-narrow-dark.svg#gh-dark-mode-only">

mlx-lm, the standard way of running models on a Mac, answers several requests
together, but it gets no faster from four of them to eight: it writes 87 tokens
per second for four requests and the same 87 for eight. Locals keeps getting
faster as requests are added, up to three times mlx-lm's speed with eight at
once.

It is faster for a single agent too: when the reply repeats a file it is
rewriting, after a restart, and in long conversations. The table has these
cases, on a MacBook Pro with an M2 Pro and 16 GB and Qwen3.5-4B, the default
model.

<br clear="right">

| On a MacBook Pro with an M2 Pro and 16 GB, Qwen3.5-4B | Without Locals | With Locals | |
|---|---|---|---|
| 8 requests at once | 87 tokens/s (mlx-lm) | 271 tokens/s | 3.1x |
| 8 agents asking at once: time to the first word | 42 s (Ollama) | 1.6 s | 26x sooner |
| One agent rewriting a 100-line file | 43 tokens/s (mlx-lm) | 128 tokens/s | 3.0x |
| An agent's first request after a restart | 16 s (mlx-lm) | 1.7 s | 9.6x sooner |
| A follow-up question about a 48,000-token document | out of memory (mlx-lm) | 0.6 s | |
| 16 coding agents calling tools (Qwen3.5-2B, from the paper) | 75 s (mlx-lm) | 29 s | 2.5x |
| 40 programming problems from LiveCodeBench, 8 at a time (from the paper) | 20 min (mlx-lm) | 8 min | 2.5x |

<img alt="Qwen3.5-4B through the server, 1 to 16 requests at once. M2 Pro · 16 GB: mlx-lm [51, 79, 88, 75, 124], Locals [65, 116, 150, 244, 310]. M2 Max · 96 GB: mlx-lm [91, 121, 142, 152, 267], Locals [104, 177, 244, 403, 530]. M5 Pro · 24 GB: mlx-lm [86, 151, 232, 258, 333], Locals [90, 161, 253, 382, 508]." src="https://raw.githubusercontent.com/Generated-Computers/Locals/main/docs/assets/charts/macs.svg#gh-light-mode-only" width="100%">
<img alt="Qwen3.5-4B through the server, 1 to 16 requests at once. M2 Pro · 16 GB: mlx-lm [51, 79, 88, 75, 124], Locals [65, 116, 150, 244, 310]. M2 Max · 96 GB: mlx-lm [91, 121, 142, 152, 267], Locals [104, 177, 244, 403, 530]. M5 Pro · 24 GB: mlx-lm [86, 151, 232, 258, 333], Locals [90, 161, 253, 382, 508]." src="https://raw.githubusercontent.com/Generated-Computers/Locals/main/docs/assets/charts/macs-dark.svg#gh-dark-mode-only" width="100%">

Bigger models gain more on the M2 Max: 3.0x for Qwen3.5-9B and 3.1x for a 27B
model with eight requests at once. On the M5 Pro the gain is smaller, because
mlx-lm is much faster there: MLX has its own kernels for the M5's neural
accelerators, and these numbers were measured before Locals had its own. M1, M3
and M4 chips have not been measured yet: results from them are welcome as
[issues](https://github.com/Generated-Computers/Locals/issues), with the output
of `locals bench` and `locals tune --report`.

## Benchmarks

Every table, and how each was measured, is in
[Benchmarks](https://github.com/Generated-Computers/Locals/blob/main/docs/benchmarks/README.md). Unless a chart says otherwise, it was
measured on a MacBook Pro with an M2 Pro (19-core GPU) and 16 GB, with
Qwen3.5-4B (`mlx-community/Qwen3.5-4B-MLX-4bit`), MLX 0.32 and mlx-lm 0.32.

<img alt="M2 Pro · 16 GB: Qwen3.5-2B 3.1x (188 to 576 tokens/s), MiniCPM5-2B 3.0x (160 to 478 tokens/s), LFM2.5-2.6B 2.8x (144 to 404 tokens/s), Qwen3.5-4B 3.1x (87 to 271 tokens/s), Gemma 4 E4B 2.8x (80 to 224 tokens/s). M2 Max · 96 GB: Qwen3.5-4B 2.66x (152 to 403 tokens/s), Qwen3.5-9B 3.03x (72 to 220 tokens/s), Qwen3.8-27B 3.13x (25 to 78 tokens/s). M5 Pro · 24 GB: Qwen3.5-4B 1.48x (258 to 382 tokens/s), Qwen3.5-9B 1.58x (145 to 229 tokens/s)." src="https://raw.githubusercontent.com/Generated-Computers/Locals/main/docs/assets/charts/models.svg#gh-light-mode-only" width="100%">
<img alt="M2 Pro · 16 GB: Qwen3.5-2B 3.1x (188 to 576 tokens/s), MiniCPM5-2B 3.0x (160 to 478 tokens/s), LFM2.5-2.6B 2.8x (144 to 404 tokens/s), Qwen3.5-4B 3.1x (87 to 271 tokens/s), Gemma 4 E4B 2.8x (80 to 224 tokens/s). M2 Max · 96 GB: Qwen3.5-4B 2.66x (152 to 403 tokens/s), Qwen3.5-9B 3.03x (72 to 220 tokens/s), Qwen3.8-27B 3.13x (25 to 78 tokens/s). M5 Pro · 24 GB: Qwen3.5-4B 1.48x (258 to 382 tokens/s), Qwen3.5-9B 1.58x (145 to 229 tokens/s)." src="https://raw.githubusercontent.com/Generated-Computers/Locals/main/docs/assets/charts/models-dark.svg#gh-dark-mode-only" width="100%">

Models quantized to 4 bits in the usual way (in groups of 64) gain 2.3x to 3.3x
with 8 requests at once; other formats run at mlx-lm's speed
([below](#where-locals-is-not-faster)).

### Against other servers

<img alt="Qwen3.5-4B, 1,000-token prompts, 8 requests at once on an M2 Pro. Time to the first token: Locals 1.6 s, llama.cpp 2.1 s, Magnitude 16.1 s, Ollama 41.8 s. Tokens per second: Locals 110, llama.cpp 71, Magnitude 42, Ollama 34." src="https://raw.githubusercontent.com/Generated-Computers/Locals/main/docs/assets/charts/servers.svg#gh-light-mode-only" width="100%">
<img alt="Qwen3.5-4B, 1,000-token prompts, 8 requests at once on an M2 Pro. Time to the first token: Locals 1.6 s, llama.cpp 2.1 s, Magnitude 16.1 s, Ollama 41.8 s. Tokens per second: Locals 110, llama.cpp 71, Magnitude 42, Ollama 34." src="https://raw.githubusercontent.com/Generated-Computers/Locals/main/docs/assets/charts/servers-dark.svg#gh-dark-mode-only" width="100%">

Ollama 0.40.5, Magnitude 0.2.9 and llama.cpp `b11724`, one at a time on the GPU,
each with its own 4-bit build of the model, measured with SemiAnalysis's
InferenceX client (temperature 0, replies of natural length). The tables for
1,000- and 8,000-token prompts and for Gemma 4 are in
[Benchmarks](https://github.com/Generated-Computers/Locals/blob/main/docs/benchmarks/README.md#3-against-other-servers).

### Long prompts

**No pause while a long prompt is read.** When an agent sends an 8,000-token
prompt while others are getting answers, Locals reads it in the same passes as
their next tokens, so their replies keep streaming: the longest gap in them went
from 12 s to 3 s, with the same throughput, against reading the prompt on its
own. A 3,000-token request that arrives during a 30,000-token one gets its first
token after 7 s instead of 41.

### Where Locals is not faster

- **One request alone, with nothing to reuse**: about the same as mlx-lm (64
  against 61 tokens per second on the M2 Pro). It is faster alone when the reply
  repeats the prompt (file rewrites) or the prompt is cached.
- **Prompt-bound work**: reading a prompt is limited by the GPU's arithmetic.
  With 8,000-token prompts and 8 requests at once the server writes 57 tokens
  per second; most of the time goes into reading.
- **Formats outside the tuned kernels**: 4-bit affine quantization in groups of
  64 is covered; mxfp4 (a mixture-of-experts model, Mellum) ran at mlx-lm's
  speed.
- **The M5's neural accelerators**: MLX's own kernels already use them, so the
  gain there is 1.5x, not 3x (before Locals' own `nax` kernel, which is
  experimental).

## Works with your agents

<p align="center">
<img src="https://raw.githubusercontent.com/Generated-Computers/Locals/main/docs/assets/agents/hermes.png" width="12.4%" alt="Hermes Agent" title="Hermes Agent"><img src="https://raw.githubusercontent.com/Generated-Computers/Locals/main/docs/assets/agents/kilo.png" width="12.4%" alt="Kilo Code" title="Kilo Code"><img src="https://raw.githubusercontent.com/Generated-Computers/Locals/main/docs/assets/agents/opencode.png" width="12.4%" alt="OpenCode" title="OpenCode"><img src="https://raw.githubusercontent.com/Generated-Computers/Locals/main/docs/assets/agents/openhands.png" width="12.4%" alt="OpenHands" title="OpenHands"><img src="https://raw.githubusercontent.com/Generated-Computers/Locals/main/docs/assets/agents/cline.png" width="12.4%" alt="Cline" title="Cline"><img src="https://raw.githubusercontent.com/Generated-Computers/Locals/main/docs/assets/agents/aider.png" width="12.4%" alt="Aider" title="Aider"><img src="https://raw.githubusercontent.com/Generated-Computers/Locals/main/docs/assets/agents/roo.png" width="12.4%" alt="Roo Code" title="Roo Code"><img src="https://raw.githubusercontent.com/Generated-Computers/Locals/main/docs/assets/agents/openclaw.png" width="12.4%" alt="OpenClaw" title="OpenClaw">
</p>

Locals works with the coding agents and assistants people already use, on a
model running on your Mac. All of these but Roo Code were tested end to end with
Qwen3.5-4B on a 16 GB Mac (Cline and Kilo Code through their command-line
versions), on real tasks such as writing a program, running it and reporting
what it printed. One command starts Locals and connects the tool to it:

| Tool | Run |
|---|---|
| [Hermes Agent](https://github.com/NousResearch/hermes-agent) | `locals launch hermes` |
| [Kilo Code](https://github.com/Kilo-Org/kilocode) | `locals launch kilo` |
| [OpenCode](https://github.com/anomalyco/opencode) | `locals code ~/my-project` |
| [OpenHands](https://github.com/OpenHands/OpenHands) | `locals launch openhands` |
| [Cline](https://github.com/cline/cline) | `locals launch cline` |
| [Aider](https://github.com/Aider-AI/aider) | `locals launch aider` |
| [Roo Code](https://github.com/RooCodeInc/Roo-Code) | in VS Code, the settings from `locals launch editor` ([how](#use-it-in-apps-and-editors)) |
| [OpenClaw](https://github.com/openclaw/openclaw) | `locals launch openclaw` |
| [Claude Code](https://github.com/anthropics/claude-code) | `locals launch claude` (through Anthropic's Messages API, which Locals also answers) |

`locals launch list` shows every tool it can open. Locals keeps running in the
background after you close a tool: `locals status` shows what it is doing and
`locals stop` stops it.

<sub>The logos belong to their projects and are shown only to say that Locals
works with these tools.</sub>

## Getting started

You need a Mac with Apple silicon (M1 or newer) and macOS 14 or newer. A Mac
with 16 GB of memory gives the best results; with 8 GB, use one of the smaller
models.

Open the Terminal app and run:

```bash
curl -LsSf https://raw.githubusercontent.com/Generated-Computers/Locals/main/install.sh | sh
```

Then open a new Terminal window (the installer adds Locals to your shell's
PATH, which only new windows read) and start a coding assistant on one of your
projects:

```bash
locals code ~/my-project
```

After the first start, which downloads the model, Locals starts in seconds.

- **OpenCode** uses Locals as its default model from then on, so plain
  `opencode` uses it too; `locals disconnect opencode` gives OpenCode its own
  settings back.
- **To update** Locals, run the install command again, or `uv tool upgrade locals`.
- **To remove** it, run `locals stop`, `locals disconnect opencode` and
  `uv tool uninstall locals`.
- **With the uv package manager**, you can install from PyPI with
  `uv tool install --python 3.12 locals` instead.

### Coming from Ollama, LM Studio, mlx-lm or llama.cpp

Locals installs next to them and changes nothing of theirs: it has its own port
(8321) and its own folders. Only the memory is shared, so quit the other one
while Locals runs; two models at once rarely fit. Locals remembers the model and
port you start it with for later commands.

**Ollama.** Quit Ollama, then let Locals answer on Ollama's port. Apps set up
for Ollama (Open WebUI, Raycast, Continue) and the `ollama` command itself keep
working unchanged, whatever model name they ask for:

```bash
osascript -e 'quit app "Ollama"'      # or: brew services stop ollama
locals launch --model qwen3.5:4b ollama
```

Ollama's model names work in Locals, and for a model Locals does not know it
names the MLX version on Hugging Face to use instead. Ollama's own downloads
are in its own format (GGUF for most models), so a model is downloaded once
more, in MLX's. To
go back, run `locals stop` and start Ollama.

**LM Studio.** LM Studio's MLX models run in Locals where they are, with no
second download. Stop LM Studio's server and start Locals on its port, so apps
that use it keep working:

```bash
locals start --model ~/.lmstudio/models/mlx-community/Qwen3.5-4B-MLX-4bit --port 1234
```

**mlx-lm.** The same models and the same download folder, so nothing downloads
again. `locals serve` takes the place of `mlx_lm.server`, with the same API:

```bash
locals serve --model mlx-community/Qwen3.5-4B-MLX-4bit --port 8080
```

**llama.cpp.** Locals runs MLX models, not GGUF files; give it one and it names
the MLX version of the same model. Start it on `llama-server`'s port to keep
your clients:

```bash
locals start --model qwen --port 8080
```

**Any other server with the OpenAI API** (vLLM, LocalAI): point your client at
`http://127.0.0.1:8321/v1`, or start Locals on the port the client already uses
with `--port`.

## Examples

**Work on a project with an assistant.** This opens OpenCode in your project, where
you can ask for changes in plain words and watch it read, edit and test your code:

```bash
locals code ~/my-project
```

**Give it one task and get the result.** The assistant does the task from start
to finish without opening a window, and prints what it did:

```bash
locals code ~/my-project --run "add a --verbose flag to cli.py and run the tests"
```

**Let a team of agents do a bigger task.** Several agents work on the parts of
the task at the same time, each in its own copy of your project, and your tests
decide when it is done. Your project is changed only when the tests pass:

```bash
locals run "write wordcount.py with a function count_words(text) and tests in test_wordcount.py" \
    --dir ~/my-project --check "python3 -m pytest -q"
```

**Ask a question about your code.** An agent reads the project and prints the
answer:

```bash
locals run "Which function parses dates, and which format does it expect?" --dir ~/my-project
```

**Chat with the model** in the Terminal, like a private chatbot:

```bash
locals chat
```

**Turn text into structured data.** Describe the fields you want in a JSON schema,
for example in a file called `person.json`:

```json
{"type": "object",
 "properties": {"name": {"type": "string"}, "age": {"type": "integer"}, "email": {"type": "string"},
                "status": {"enum": ["pending", "approved", "rejected"]}, "tags": {"type": "array", "items": {"type": "string"}}},
 "required": ["name", "age", "email", "status", "tags"]}
```

Then the answer always follows it, field by field:

```bash
locals generate --prompt "Ana Silva, 29, ana@example.com, application approved, tags: vip, early" \
    --schema person.json
```

```json
{"name":"Ana Silva","age":29,"email":"ana@example.com","status":"approved","tags":["vip","early"]}
```

## Use it in apps and editors

Start Locals once with the model you want; it keeps running in the background:

```bash
locals start --model qwen
```

**The OpenCode app.** Run `locals setup --model qwen` once, then choose Locals in
OpenCode's model list. This works in the desktop app, the editor extension and
the Terminal version alike.

**Kilo Code, Cline and Roo Code in VS Code**, and **Continue, Zed and JetBrains.**
Choose the provider called "OpenAI Compatible" and enter these values. Run
`locals launch editor` to print them for the model that is running.

| Setting | What to enter |
|---|---|
| Base URL | `http://127.0.0.1:8321/v1` |
| API key | any text, for example `local` |
| Model | the model's name from the table below, for example `locals/qwen3.5-4b` |
| Context window | the number `locals launch editor` prints, if the extension asks for it |

**Apps that work with Ollama**, such as Open WebUI or Raycast, need no settings:
run `locals launch ollama`.

## Models

Locals picks a model that fits your Mac's memory, so most people never need to
change it. To use another one, start Locals with its name, for example
`locals start --model lfm`. Locals runs one model at a time. The last two
columns are speeds in tokens per second (tps) with 8 requests at once, on the
M2 Pro with 16 GB above.

| Model | Start it with | Name in your editor | Size | mlx-lm | Locals |
|---|---|---|---|---|---|
| Qwen3.5-4B (the default) | `--model qwen` | `locals/qwen3.5-4b` | 2.8 GB | 87 tps | 271 tps |
| LFM2.5-2.6B | `--model lfm` | `locals/lfm2.5-2.6b` | 1.5 GB | 144 tps | 404 tps |
| MiniCPM5-2B | `--model minicpm` | `locals/minicpm5-2b` | 1.3 GB | 160 tps | 478 tps |
| LFM3-1.7B | `--model lfm3` | `locals/lfm3-1.7b` | 1.0 GB | 207 tps | 620 tps |
| Gemma 4 E4B | `--model gemma` | `locals/gemma-4-e4b-it` | 4.8 GB | 80 tps | 224 tps |

On a Mac with less than 12 GB of memory, the default is Qwen3.5-2B instead
(`--model qwen3.5-2b`; `locals/qwen3.5-2b` in your editor).

On a Mac with 24 GB or more, Recursive's Flint (40B, 2.5B active per token) runs
with `--model flint` (`locals/flint` in your editor; 17.8 GB). On an M4 Pro with
24 GB: 117 tps for one request and 319 with 8 at once, where mlx-lm gives 85 and
202. A 24 GB Mac gives the GPU 16 GB unless told otherwise; `locals start` says
how to raise that, until the next restart. For long work, `LOCALS_KV_BITS=8`
keeps Flint's keys and values in 8 bits: requests up to 67,584 tokens instead of
about 35,800, writing 4 to 13% slower.

`--model qwenputer` runs [Qwenputer](docs/qwenputer/README.md), Qwen3.5-4B with a
RISC-V computer compiled into its weights that runs the model's `calc` tool
exactly, inside the model (`locals/qwen3.5-4b-qwenputer` in your editor). Its
first start makes the computer from the 18.8 GB checkpoint, with its authors'
package installed. Then it writes as fast as Qwen3.5-4B (68 tokens/s on the M2
Pro, one request at a time) and answers a calc question in about 2.5 seconds;
the computer's runs are made on the CPU's performance cores, while Qwen keeps
the GPU, so 8 calc questions at once go through at about 155 tokens/s in total.

`--model qwenputer-cpu` is the same model with its computer also doing work a
client's tools would do on the Mac's CPU, slower (107 tokens/s for the same 8 calc
questions at once). It counts letters and words, reverses text, sorts numbers,
converts bases and does date arithmetic for the model (a toolbox of its own
programs), so those questions are answered exactly, without a client running
tools for it: 80 of 80 such questions right, where Qwen3.5-4B alone gets 38.
Sixty tools in all: JSON, tables, statistics, money, primes, units, regular
expressions, logic, text, times, check digits, hashes, notes and a small Python
(40 of 45 such questions right, Qwen3.5-4B alone 31). It also checks each call
of your tools against its schema before your client gets it, and each long
number its answer copies from the computer's results.

Each model also has a thinking mode, in which it reasons before it answers: add
`-thinking` to the name, for example `locals/lfm2.5-2.6b-thinking`. LFM3 thinks
by default, as its own template does: with thinking off it reasoned in its
answers instead, and finished 10 of our 18 agent tasks where it finished 15
thinking (a request turns it off with `"reasoning_effort": "none"`). The smaller
models are good choices for a Mac with 8 GB of memory, and other models made for
Apple silicon on [Hugging Face](https://huggingface.co/mlx-community) work too.

Conversations can be long: up to about 178,000 tokens with the default model
on a 16 GB Mac, a few hundred pages of text. On the M2 Pro, reading a
170,000-token document takes about 12 minutes the first time, and follow-up
questions about it start in 2 seconds. OpenCode is set up for 32,000 tokens,
and OpenClaw, Hermes Agent and Kilo Code for 64,000, which keeps each of their
steps quick.

### Inkling 2 Mini

Thinking Machines' [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)
needs a Mac with 24 GB of memory or more, and about 37 GB of free disk while
its build is made. For now it needs Locals from GitHub (this also updates an
installed Locals):

```bash
uv tool install --python 3.12 git+https://github.com/Generated-Computers/Locals
```

Make its build once. This downloads the 19.5 GB release and its 0.64 GB draft
model to `~/models/Inkling-2-Mini` and writes the 16.2 GB build to
`~/models/Inkling-2-Mini-MLX-nvfp4`; the release's folder can be deleted
afterwards:

```bash
uvx --python 3.12 --from git+https://github.com/Generated-Computers/Locals python -m locals.convert_inkling
```

A build made with an earlier Locals has no draft model, and runs without it.
After updating Locals, this adds it (it downloads the draft model's 0.64 GB
alone):

```bash
uvx --python 3.12 --from git+https://github.com/Generated-Computers/Locals python -m locals.convert_inkling --draft-only
```

Then use it like any model, by its folder (`locals/inkling-2-mini-mlx-nvfp4`
in your editor):

```bash
locals code ~/my-project --model ~/models/Inkling-2-Mini-MLX-nvfp4
```

On an M4 Pro with 24 GB, after the first token: 76 tokens/s writing a file
through a tool (stock MLX: 17), 60 writing a new one, 36 for prose (17), and 79
and 95 tokens/s with four and eight requests at once (50 and 48). The draft
model guesses the next tokens for a request alone, and Locals checks them all in
one pass: in a conversation of 7,000 tokens, thinking about code went from 37 to
65 tokens/s with it. An agent's next request there starts answering after 0.6 s.
`LOCALS_INKLING_DRAFT=0` runs without the draft model. Long conversations are
kept on the SSD too: on that M4 Pro, each next request of a 32,000-token
conversation answers after about 1 s, where it read the whole conversation
again for 142 to 154 s.

`--adapter` makes a second build with a direction adapter applied, for example
AtomicChat's uncensored one (`Inkling-2-Mini-Uncensored-LoRA.gguf`, 44 MB, in
[AtomicChat/Inkling-2-Mini-Uncensored-GGUF](https://huggingface.co/AtomicChat/Inkling-2-Mini-Uncensored-GGUF)).
The new build links the first one's files, adds 0.7 GB and writes within a few
percent of its speed; the first build stays as it is:

```bash
uvx --from huggingface_hub hf download AtomicChat/Inkling-2-Mini-Uncensored-GGUF Inkling-2-Mini-Uncensored-LoRA.gguf --local-dir ~/models
```

```bash
uvx --python 3.12 --from git+https://github.com/Generated-Computers/Locals python -m locals.convert_inkling --adapter ~/models/Inkling-2-Mini-Uncensored-LoRA.gguf --out ~/models/Inkling-2-Mini-Uncensored-MLX-nvfp4
```

Then use it by its folder, `--model ~/models/Inkling-2-Mini-Uncensored-MLX-nvfp4`.

A 24 GB Mac gives the GPU 16 GB unless told otherwise, less than the build and
its caches need; `locals start` says how to raise that, until the next restart.
[How Locals runs it](docs/runtime/README.md#inkling-2-mini-modelsinkling2_looppy-inklingpy),
[all its numbers](docs/benchmarks/README.md#13-thinking-machines-inkling-2-mini-m4-pro-24-gb).

### Inkling 2 Mini Base

Thinking Machines' [Inkling 2 Mini Base](https://huggingface.co/thinkingmachines/Inkling-2-Mini-Base)
is Inkling 2 Mini before post-training: the same network with other weights,
a model that continues the text it is given. Its release has no chat
template and no draft model, and its makers say it is for research and
fine-tuning, not for an assistant. It needs what Inkling 2 Mini needs: a Mac
with 24 GB or more, the GPU's memory limit raised (`locals start` says how),
and Locals from GitHub. Name it and the first command makes its build (a
19.5 GB download to `~/models/Inkling-2-Mini-Base`, which can be deleted
afterwards, and a 15.6 GB build in `~/models/Inkling-2-Mini-Base-MLX-nvfp4`):

```bash
locals serve --model inkling-base
```

A disk without the 35 GB for both is told so before the download. With
`--link` the build keeps most of the experts in the release's file instead of
copying them: 4.1 GB beside the release, which then has to stay.

```bash
uvx --python 3.12 --from git+https://github.com/Generated-Computers/Locals python -m locals.convert_inkling --repo thinkingmachines/Inkling-2-Mini-Base --link
```

Send it text to continue, at `/v1/completions` (or Ollama's `/api/generate`
with `"raw": true`):

```bash
curl http://127.0.0.1:8321/v1/completions -H 'Content-Type: application/json' -d '{"prompt": "Water boils at 100 degrees Celsius, and it freezes at", "max_tokens": 12}'
```

A chat request is refused with the reason: Locals does not make up a chat
format the model was never trained on.

On an M4 Pro with 24 GB, through the server at temperature 0, 256 tokens
each: 35 tokens/s for one request, 57 for two, 82 for four and 94 for eight
at once, where mlx-lm's generator on the same build writes 16, 31 and 49 for
one, two and four (eight were not run there). A prompt is read at about 300 tokens/s, and a base model is asked
the same long prompt many times, so Locals keeps a text prompt's state: a
2,446-token prompt asked again starts after 0.08 s instead of 7.8 s, the
same with another ending after 0.15 s, and a 7,561-token one after 5.3 s
instead of 25.5 s. A 30,000-token text is read in 120 s (249 tokens/s), its
reply written at 23 tokens/s, and asked again after a restart it answers
after 7 s from the copy on the SSD (Inkling 2 keeps its long layers' keys and
values in 8 bits, which is what leaves that Mac room for it).
Against Inkling 2 Mini it predicts plain text a little better (2.5 to 6.7% lower
loss on five kinds of text) and is no better at patterns shown by example;
Inkling 2 Mini is the one with chat, tools and a draft model.
[How Locals runs it](docs/runtime/README.md#inkling-2-mini-modelsinkling2_looppy-inklingpy),
[its numbers](docs/benchmarks/README.md#13-thinking-machines-inkling-2-mini-m4-pro-24-gb).

### Qwen4-35B-A3B

Alibaba's [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (text
only here) needs a Mac with 24 GB of memory or more and about 50 GB of free
disk while its build is made. For now it needs Locals from GitHub, as Inkling 2
Mini does. Make its build once. This downloads the 113.6 GB release one file at
a time, deleting each file once it is converted, and writes the 38 GB build to
`~/models/Qwen4-35B-A3B-MLX-mixed-3-4bit` (17.5 GB of weights, and the model's
20.5 GB table of n-gram embeddings, which stays on the SSD). It can be stopped
and run again; it goes on where it stopped:

```bash
uvx --python 3.12 --from git+https://github.com/Generated-Computers/Locals python -m locals.convert_qwen4
```

Then use it by its folder:

```bash
locals code ~/my-project --model ~/models/Qwen4-35B-A3B-MLX-mixed-3-4bit
```

On an M4 Pro with 24 GB, through the server at temperature 0: 73 tokens/s for
one request and 165 for eight at once, where mlx-lm's generator on the same
build gives 33 and 103. The model's own drafting head guesses the next tokens
for a request alone and Locals checks them in one pass: code went from 70 to
80 tokens/s and JSON from 79 to 91; prose stays where it was (71 to 73).
`LOCALS_QWEN4_DRAFT=0` runs without the head. Prompts are read at 690 tokens/s.
The build takes 17.5 GB of memory, so a 24 GB Mac has little left: with 4 GB
of other apps open, 7% of its memory was free after a request with tools.
Close what you can, serve four requests at once at most (`--slots 4`), and
raise the GPU's memory limit as for Inkling 2 Mini. [How Locals runs it](docs/runtime/README.md#qwen4-35b-a3b-modelsqwen4_moepy-qwen4_fastpy),
[all its numbers](docs/benchmarks/README.md#14-alibabas-qwen4-35b-a3b-m4-pro-24-gb).

### ZAYA1.5-8B-Diffusion

Zyphra's [ZAYA1.5-8B-Diffusion](https://huggingface.co/Zyphra/ZAYA1.5-8B-Diffusion)
is a model that drafts its own next tokens: each pass also fills in a block
of mask tokens after the text, and the next pass checks those drafts with
the model's ordinary output, so the reply is the one it would write a token
at a time. For now it needs Locals from GitHub, as Inkling 2 Mini does. Name
it and the first command makes its build (a 19 GB download, a file at a time,
each converted and removed; 5.9 GB of weights stay in
`~/models/ZAYA1.5-8B-Diffusion-MLX-mixed-4-8bit`):

```bash
locals code ~/my-project --model zaya
```

On an M4 Pro with 24 GB, through the server at temperature 0: 113 tokens/s
for one request and 341 for eight at once, where mlx-lm's generator on the
same build gives 29 and 168. Drafting helps where the text is predictable:
alone, the model writes code at 148 tokens/s and JSON at 178, against 125
and 131 a token at a time. On prose most drafts are refused and a pass with
drafts costs that Mac five ordinary steps, so Locals stops drafting for a
while when it does not pay (118 tokens/s against 122 there).
`LOCALS_ZAYA_DRAFT=0` turns drafting off. Zyphra reports up to 2.1 times
from drafting on a data-center GPU; on a Mac each of a pass's 24 rows reads
its own expert from memory, which is what limits it.
[How Locals runs it](docs/runtime/README.md#zaya15-8b-diffusion-modelszayapy-zaya_fastpy),
[all its numbers](docs/benchmarks/README.md#16-zyphras-zaya15-8b-diffusion-m4-pro-24-gb).

### Muse Glimmer 1.5

Meta's [Muse Glimmer 1.5](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)
(released 2026-12-18) is a dense model of 30 billion parameters for agents and
coding: unlike the mixtures of experts above, every token reads all of its
weights. Meta also released it at 4 bits, trained that way
([Muse-Glimmer-1.5-30B-INT4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4)).
Locals' build is those weights as they are: the trained 4-bit codes are not
rounded again, only repacked for MLX (14.8 GB; text only, the vision encoder is
left out). For now it needs Locals from GitHub, as Inkling 2 Mini does. Name it
and the first command makes its build (a 14.4 GB download, a file at a time,
each converted and removed; the build stays in
`~/models/Muse-Glimmer-1.5-30B-INT4-MLX-4bit`):

```bash
locals code ~/my-project --model muse-glimmer
```

It is a model for 24 GB Macs and up, and on 24 GB `--slots 4` leaves room.

`--model muse-glimmer-uncensored` is the same model with
[AtomicChat's](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF)
edit, which takes a refusal direction out of what each layer writes. AtomicChat
publishes it as GGUF files and as a 9 MB adapter; Locals applies the adapter as
the model runs, so the build is the first one's weight files, linked, and 3 MB
of its own, and no weight is rounded again. What the edit does to the model's
answers is AtomicChat's work: on the four questions we asked both builds, the
one refusal stayed a refusal.

On an M4 Pro with 24 GB (the GPU allowed 20 GB), through each server at
temperature 0, replies of 256 tokens: 16 tokens/s for one request, which is what
mlx-lm's own server writes on the same build (16; llama.cpp on Meta's GGUF of
the same weights, 14), because one request is as fast as the Mac reads 12.5 GB
of weights. With several requests Locals writes 27, 35 and 67 tokens/s for 2, 4
and 8 at once, where mlx-lm's server answers them one after another (15 in
total, the last of eight starting after a minute). Its replies are mlx-lm's
token for token (24 of 24 test prompts, 3,504 tokens), it got 120 of 120 of the
benchmark's tasks and 32 of 32 tool calls right with either build, and the
Mac's free memory did not fall under 16%. A prompt is read at 91 tokens/s, so a
long first prompt is a wait (37 s for 3,350 tokens); a follow-up starts in 1.1 s.
[How Locals runs it](docs/runtime/README.md#muse-glimmer-15-convert_musepy-muse_fastpy-modelsmuse_glimmerpy),
[all its numbers](docs/benchmarks/README.md#17-metas-muse-glimmer-15-m4-pro-24-gb).

### Qwen 3.8, by the Mac's memory

`--model qwen3.8` is the Qwen 3.8 the Mac holds:

| The Mac's memory | `qwen3.8` is | Weights |
|---|---|---|
| 256 GB or more | Qwen3.8-Flash-Next, every large layer at the release's 8 bits | 136 GB |
| 128 GB to 255 GB | Qwen3.8-Flash-Next at 4 bits | 73 GB |
| under 128 GB | [Qwen3.8-27B](https://huggingface.co/mlx-community/Qwen3.8-27B-4bit) at 4 bits | 15 GB |

```bash
locals code ~/my-project --model qwen3.8
```

On a Mac that holds Flash-Next, the first command that names it makes its
build from Alibaba's release (the 185.5 GB download and conversion described
below; it can be stopped and run again), and later commands use the build.
A build of other bits made by hand is used if it is the one there.
`qwen3.8-27b` and `qwen3.8-flash` name one of the two on any Mac.

The 27B is the family's dense model (64 layers, Qwen3.5's architecture), not
a smaller Flash-Next: no quantization brings Flash-Next's 125B parameters and
51 GB table to a small Mac. It is made for 32 GB and up. On a 24 GB M4 Pro
with the GPU limit raised it loads in 13 s and answers correctly at 13 to 15
tokens/s at best, but with other apps open it has under 5 GB left: four
requests at once or a 5,250-token prompt took that Mac to 3 to 5% of its
memory free.

To test the model a Mac gets on its real weights (ten questions with one
right answer each, through the server; nothing is downloaded, and the server
is stopped if the Mac runs short of memory):

```bash
LOCALS_QWEN38_REAL=1 python -m pytest tests/test_qwen38_real.py -v -rs
```

The same file then asks Qwen4-35B-A3B's build if it is on the Mac, which is
Flash-Next's code at a size a 24 GB Mac holds. On the 24 GB M4 Pro, with
other apps open: Qwen4-35B-A3B's build passed the eight questions that Mac
has room for (four at once and the long prompt are skipped where under 6 GB
is left beside the model), at 23 to 66 tokens/s; the 27B answered every
question but the long prompt, during which the Mac ran short of memory and
the server was stopped. On a Mac that holds Flash-Next the file tests
Flash-Next: that run has not been made.

### Qwen3.8-Flash-Next

Alibaba's [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next-FP8)
(the open weights behind the hosted Qwen3.8-Flash; text only here) is the
architecture of Qwen4-35B-A3B at a larger size: 125B parameters of which a
token uses 6B, a 51B table of n-gram embeddings and a drafting head. It needs
a Mac with 128 GB of memory or more (the 4-bit build is 73 GB of weights and a
51 GB table that can stay on the SSD) and is made for the ones with much more,
a 512 GB Mac Studio among them. For now it needs Locals from GitHub.

Nobody has run the whole model in Locals yet: it was written and timed on a
24 GB Mac with a stand-in of the model's real shapes and random weights. Of
the release itself, its tokenizer and chat template and three of its 131
weight files have been through Locals: the converter end to end, and one
whole layer of real weights through the kernels a token's step uses. So check
the Mac first. This makes the stand-in (8 to 14 GB, a few minutes, no
download), times a token's step and says whether every layer took its fast
path:

```bash
uvx --python 3.12 --from git+https://github.com/Generated-Computers/Locals python -m locals.qwen38_check
```

Then make the build. This downloads the 185.5 GB release one file at a time,
deleting each once it is converted (a file converts in seconds, so the
download is the time). It can be stopped and run again, and it says before it
starts what it will write and whether the disk has room. On a Mac with 256 GB
of memory or more every large layer keeps 8 bits, the release's own width
(`~/models/Qwen3.8-Flash-Next-MLX-8bit`: 136 GB of weights, about 190 GB with
the table); on others they are 4-bit (`...-MLX-4bit`: 73 GB, about 125 GB):

```bash
uvx --python 3.12 --from git+https://github.com/Generated-Computers/Locals python -m locals.convert_qwen38
```

The 4-bit build is the faster one, on a large Mac too (`--expert-bits 4
--bits 4`): the stand-in's step on an M4 Pro's GPU is 26.8 ms at 4 bits and
36.5 at 8. The 8-bit one is closer to the release: on a layer of the real
weights its outputs differ from the release's by 2 to 6%, the 4-bit build's
by 15 to 20%. To see what the difference costs on your Mac before downloading
anything, run the check a second time with `--expert-bits 4 --bits 4` and
compare the two steps.

Check the build (the same report, on the real weights, with a fact and a
little code the model writes), then use it by its folder, or as `qwen3.8`:

```bash
uvx --python 3.12 --from git+https://github.com/Generated-Computers/Locals python -m locals.qwen38_check ~/models/Qwen3.8-Flash-Next-MLX-8bit
```

```bash
locals code ~/my-project --model ~/models/Qwen3.8-Flash-Next-MLX-8bit
```

On a GPU other than an M4 Pro's the model measures a few of its own settings
for a second or two when it loads. [How Locals runs it](docs/runtime/README.md#qwen38-flash-next-convert_qwen38py-qwen38_checkpy),
[what was measured, and on what](docs/benchmarks/README.md#15-alibabas-qwen38-flash-next-a-stand-in-on-an-m4-pro).

## Using it from your own code

Locals understands the same requests as the OpenAI and Ollama services, so
programs written for them work with it unchanged. Start Locals with
`locals start`, then point your program at `http://127.0.0.1:8321/v1`:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8321/v1", api_key="local")
reply = client.chat.completions.create(
    model="locals",  # the model the server runs
    messages=[{"role": "user", "content": "Write a haiku about the sea."}],
)
print(reply.choices[0].message.content)
```

Send many requests at once, from threads or with an async client, and Locals
answers them together; that is where it is fastest. Streaming, answers in a
fixed JSON format, function calls, the Ollama library and plain `curl` all work
as well; the [examples](https://github.com/Generated-Computers/Locals/blob/main/examples/README.md) show each of them.

## Privacy and safety

Everything runs on your Mac. Locals only accepts requests from apps on your own
computer, so a website you visit cannot use it. When a team of agents works on a
task (`locals run`, `locals solve`), the commands they run can change files only
in their own copy of your project, and in the temporary and cache folders that
tools write to. `locals code` runs OpenCode in your project itself, as OpenCode
always runs.

## If something does not work

Run `locals status`, or open http://127.0.0.1:8321 in your browser, to see whether
Locals is running and what it is doing. On a chip other than the M2 Pro and
M2 Max, whose tuning ships with Locals, it tunes itself to your chip the first
time, in the background while it is idle: 10 to 20 minutes of idle time in all.
You can use it during that time, and it gets faster once it finishes.

Questions and problems are welcome as
[issues on GitHub](https://github.com/Generated-Computers/Locals/issues).

## Documentation

| Topic | Page |
|---|---|
| How Locals works: the server, the batch engine, the prompt cache, the team of agents behind `locals run`, and every setting | [How Locals works](https://github.com/Generated-Computers/Locals/blob/main/docs/README.md) |
| Every benchmark, and how it was measured | [Benchmarks](https://github.com/Generated-Computers/Locals/blob/main/docs/benchmarks/README.md) |
| Every table with its date, commit and command; the M2 Max | [Measurements](https://github.com/Generated-Computers/Locals/blob/main/docs/measurements/README.md), [M2 Max](https://github.com/Generated-Computers/Locals/blob/main/docs/measurements/m2-max.md) |
| Why Locals is faster than mlx-lm, part by part | [Why Locals is faster](https://github.com/Generated-Computers/Locals/blob/main/docs/why-faster/README.md) |
| Streaming, JSON, function calls, the Ollama library and `curl` | [Examples](https://github.com/Generated-Computers/Locals/blob/main/examples/README.md) |
| The tests, and the end-to-end suite with real agent tools | [Tests](https://github.com/Generated-Computers/Locals/blob/main/tests/README.md), [End to end](https://github.com/Generated-Computers/Locals/blob/main/tests/e2e/README.md) |
| Working on Locals itself | [CONTRIBUTING.md](https://github.com/Generated-Computers/Locals/blob/main/CONTRIBUTING.md) |

To work on Locals:

```bash
git clone https://github.com/Generated-Computers/Locals
cd Locals
uv sync --extra dev
uv run pytest tests -q -m "not model"
```

## Citation

If you use Locals in your research, please cite the paper:

```bibtex
@article{asadulaev2026breaking,
  title   = {Breaking the Space Barrier and its Application to Language Model Inference},
  author  = {Asadulaev, Arip},
  journal = {arXiv preprint arXiv:2610.09139},
  year    = {2026}
}
```

## Also from Generated Computers

[Sequential NOR on Random and Smoothed Instances](Sequential_NOR_on_Random_and_Smoothed_Instances.pdf)
(Generated Computers, 2026) studies a P-complete recurrence on random inputs and under smoothing:
an errorless logspace algorithm above noise 3/4, a parallel iteration that is fast on every
base above noise 0.7288, hardness up to noise 0.4468 unless P is in BPNC, and lower bounds for
the natural parallel iterations. On bases in which every gate reads a fixed large distance back
it is fast from noise 0.008 on, far below the hardness level, and at every positive noise level
if one explicit model loses its open positions fast enough at one depth, as it does in
simulation; below 0.22 that model is controlled by weight functions checked in exact arithmetic.
A new section studies sound deduction that remembers three values: it is fast wherever the
pruned iteration is, and on unsmoothed random block bases the paper proves that a single derived
truth far below the output is not a bottleneck (under a stated hypothesis), toward a conjectured
linear lower bound, and computer-checked certificates give about half of the exact round counts on
every test instance. It is one standalone paper
that merges the Generated Computers manuscripts on random and smoothed Sequential NOR. Its source, the
programs behind its computer-assisted proofs and the records of automated referees are in
[`sequential-nor/`](sequential-nor/), and the deterministic lemmas behind its embeddings are
checked in Lean in [`sequential-nor-lean/`](sequential-nor-lean/).

## License

Locals is released under the Apache License 2.0. It is made by
[Generated Computers](https://github.com/Generated-Computers).

## Star history

<a href="https://github.com/Generated-Computers/Locals/stargazers">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Generated-Computers/Locals/charts/stars-dark.svg">
    <img alt="Locals' GitHub stars from its first day" src="https://raw.githubusercontent.com/Generated-Computers/Locals/charts/stars.svg" width="480">
  </picture>
</a>
