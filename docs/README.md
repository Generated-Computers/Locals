# Technical documentation

How Locals works, for anyone who wants to understand it in depth or change it.
The [main README](../README.md) is the place to start using it; these pages
explain the machinery behind it, with the names of the files, functions, flags
and settings involved.

| Page | What it covers |
|---|---|
| [Why Locals is faster](why-faster/README.md) | What Locals does differently from mlx-lm, and how much each difference counts, measured one at a time |
| [The package](../locals/README.md) | A map of the `locals` package: what each module does and how a request travels through them |
| [Server and APIs](server/README.md) | The HTTP server: endpoints, OpenAI and Ollama compatibility, request options, streaming, reply guards, context limits, security, command-line flags |
| [Batch engine](engine/README.md) | Continuous batching: the pipelined step loop, admission, prefill, mixed passes, the memory guard, sampling, constrained rows, cancellation and recovery |
| [Prompt cache](prompt-cache/README.md) | How conversations are kept between requests: checkpoints, the reply checkpoint, eviction, the disk cache, memory sizing |
| [Constrained decoding](decoding/README.md) | JSON schemas and regular expressions as token automata on the GPU, forced spans, budgets, tool-call formats of each model family, thinking modes, the library API |
| [Runtime and kernels](runtime/README.md) | Loading models, compute precision, fused layers, the Metal kernels for small batches, autotuning, model names and checks |
| [Inkling 2 Mini](runtime/README.md#inkling-2-mini-modelsinkling2_looppy-inklingpy) | Thinking Machines' looped mixture of experts on a 24 GB Mac: the build, its kernels, experts read once for the rows that share them, the draft model, walked grammars, long conversations, numbers |
| [Qwen4-35B-A3B](runtime/README.md#qwen4-35b-a3b-modelsqwen4_moepy-qwen4_fastpy) | Alibaba's 35B mixture of experts on a 24 GB Mac: the build, the n-gram table on the SSD, its kernels, batches, the drafting head, numbers |
| [ZAYA1.5-8B-Diffusion](runtime/README.md#zaya15-8b-diffusion-modelszayapy-zaya_fastpy) | Zyphra's model that drafts its own tokens: the build, the canvas, its kernels, when drafting pays on a Mac, numbers |
| [Qwen3.8-Flash-Next](runtime/README.md#qwen38-flash-next-convert_qwen38py-qwen38_checkpy) | The same architecture at 125B parameters, for Macs of 128 GB and up: the converter for its 8-bit float release, the kernels its sizes need, a step replayed by MLX, settings measured when it loads, and a check to run on the Mac |
| [Muse Glimmer 1.5](runtime/README.md#muse-glimmer-15-convert_musepy-muse_fastpy-modelsmuse_glimmerpy) | Meta's dense 30B on a 24 GB Mac: the build that keeps Meta's trained 4-bit codes, what the engine does not copy, several requests at once in groups of 128, AtomicChat's uncensored adapter without rounding a weight, the reply's messages, numbers |
| [Qwenputer](qwenputer/README.md) | Qwen3.5-4B with a computer in its weights: the checkpoint measured, the chip pack, the computer's runs on CPU cores and the GPU (rows a token touches, its sparsity kept exact), replies in a server, numbers, limits |
| [Command line](cli/README.md) | The `locals` commands, how the background server is managed, the integrations with coding tools and editors, files and environment variables |
| [Team of agents](agents/README.md) | `locals run`: planning, versions of each part, the check after every write, combining and repairing, the sandbox |
| [Benchmarks](benchmarks/README.md) | Every result measured so far, in one place: speed by requests, Mac and model, other servers, agents end to end, long conversations, quality, sampling and reliability |
| [Measurements](measurements/README.md) | Every benchmark behind the numbers in the README, what else was measured, and how to repeat it |
| [Speed and quality against other engines](measurements/engine-quality/README.md) | Inkling 2 Mini and Qwen4-35B-A3B on a 24 GB Mac in Locals, stock MLX, oMLX, MTPLX, llama.cpp, Magnitude, Strata and TensorFold: tokens per second against fidelity to the release, long documents, tool calls, the method fixed beforehand, charts |

The [tests](../tests/README.md) and [examples](../examples/README.md) folders
have their own pages.
