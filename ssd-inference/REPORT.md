# Running a model larger than memory from the SSD

Research report, 2026-12-11. M4 Pro, 24 GB, macOS 15.7.7, MLX 0.32.4, internal SSD APPLE SSD AP0512Z (500 GB, 37 GB free).
Nothing in the engine was changed, nothing committed or pushed. Scripts, raw outputs and the trace are in this folder
(`/Users/you/locals/results/ssd-research/`, ignored by git).

Every statement carries one of these labels:

- **[measured]** measured on this Mac today, by the scripts in this folder.
- **[simulated]** computed from the trace measured here and the read costs measured here; no end-to-end run.
- **[published]** claimed by the linked source, not checked here. **[published, unverified]** means the survey saw it only in a search snippet, a repost, or recalled it without opening the paper.
- **[proved]** follows from a short argument given in the text.
- **[conjectured]** my guess or an open question.

## Summary

1. **What "Qwen4 ran from the SSD and was fast" refers to.** Two different things are being merged. The fast one keeps the 20 GB n-gram embedding table on the SSD and reads 16 rows of it per token; Locals' own Qwen4 build already does this. The other streams the experts from the SSD, and the published speeds for that are 4 to 10 tokens/s on this model.
2. **The bottleneck is bytes, not latency.** One token of the Qwen4 build touches 320 of its 10,240 experts, 0.46 GB. This SSD delivers 4.3 GB/s whatever the queue depth, so a token with no experts in memory costs at least 107 ms of reading against 13 ms of computing. Once a cache is in place, latency per read is 9 to 25% of the reading time for this build and less for larger experts.
3. **A cache changes the picture because expert choices repeat.** On 8,061 tokens of real text, 42% of a token's experts were used by the token before it and 94% within the previous 64 tokens. With 40% of the experts in memory, plain LRU misses 5.6% of requests, and the simulated speed is 48 tokens/s against 77 with everything in memory.
4. **There is a factor of 2 to 3 between the simple policy and what the hardware allows.** Half of it is eviction (LRU misses twice as often as the best possible eviction) and half is overlap (reading while the GPU computes). Prefetching on the router's own early guesses, done crudely, recovered only 9 to 19%.
5. **The theory.** The Sequential NOR paper gives no theorem that applies to reading weights. The Space Barrier paper gives the right cost unit, the weight stream, and it needs one correction for experts on disk. Red-blue pebbling is the right frame and reduces here to a paging problem that the literature has not treated in this combination.
6. **The problem** (section 5): paging of bundles of 8 with a fetch that takes about one layer step, one channel, and noisy lookahead from the model's own routers; minimise stall time.
7. **Addendum (section 7), after testing the alternatives.** An expert cannot be read in part, unrelated streams share no experts, and the router's scores do not beat LRU. Prompts read a layer at a time need 43 times fewer bytes per token than generation. For generation everything reduces to the distribution of the gap between uses of an expert: two formulas reproduce LRU and the best eviction within 1.5 points, and foresight is worth a factor α^(−α/(1−α)), never more than e.
8. **Second addendum (section 8).** The Sequential NOR iteration, run on Qwen4 decoding, advances one token per round from a blank guess, so it is not a solution; its fixed-point check is what makes guessing exact. The dramatic factor is between a token that is known in advance (7.5 to 70 expert reads) and one that must be generated (114 to 320). It pays only for guesses right about 97% of the time or more: prompts, grammar-forced text, copied text.
9. **The target (section 11).** Exact generation has a proved floor, so the target lies in trading reads against quality. Letting the router prefer experts in memory halves the reads for no measurable loss and cuts them ninefold for 0.15 nats of log-loss (10% cache). The target, stated as an I/O rate-distortion function: at most 10 reads per token for at most 0.01 nats.
10. **Under the bottleneck (section 12).** On 21,842 tokens the simple rule gives 1.8 times fewer reads for +0.010 nats and 3.2 times for +0.027. Different experts' outputs are orthogonal, so an expert that is not read cannot be replaced; the divergence sits where the model is unsure. A floor for schedules that skip experts is proved, and a schedule planned with foresight, run on the model, needs half the reads of the rules without it at equal loss (19 reads at +0.035). For skipping schedules, 10 reads at 0.01 nats is excluded on two stated conditions; 10 reads at 0.03 nats is not. What is missing is foresight.
11. **A way around (section 13).** The last untried cut, a small affine stand-in for each expert, works in the first and last layers (57% and 39% of the output explained) and fails in the 38 between (0 to 14%). The wall is that an SSD can only be read: sending the input to a side that computes would cost 8 KB per expert where reading costs 1.44 MB. What remains changes the object: parameters that are looked up, decoding that is shallow, or foresight by running ahead.
12. **The run-ahead test (section 14).** Running the model ahead with absent experts skipped does predict what the next tokens will ask for: 85% of the next token's requests and 59% eight tokens ahead, on generated text. If it cost no time it would give 77% of a perfect prediction's gain, 36% fewer reads at equal loss. It costs a full token of computation per token, so it gets ahead only while the SSD wait exceeds the computation, and a wrong guess (21% of tokens) throws the lead away. Under that timing: 10 to 14% fewer reads at 49 to 66 reads a token, nothing at 25, about 1.1 times in speed where it fits. A perfect prediction costing nothing would be worth 1.3 to 1.55 times. Generation token by token with the experts on the SSD works and matches the simulations within 1%.
13. **Approaches of another kind (section 15).** With predictors set aside, the two relaxations that need none were tested. *Time:* an absent expert's output can be added a layer or two late, when its bytes arrive, so the read runs behind the computation. For every absent expert this fails (one layer late costs a quarter of the divergence of dropping them). For the low-energy ones only, with the token still waiting for the important ones, it works: at equal loss the mixed rule is 1.3 to 1.5 times faster than waiting (a tenth of the experts in memory: 47 tokens/s against 31 at KL 0.14; a fifth: 56 against 41; the same on the model's own generated answers). That is on a simulated timeline of the read channel. Run in generation from the SSD with read times measured natively (15.8), the rule works as measured and the gain is 1.1 to 1.25 times, nothing below KL 0.07: a lone expert read takes 0.70 to 0.85 ms, over two layer steps, where the simulation had one, and a waited read that meets a running one loses 0.2 to 0.35 ms. No engine was built. Half of the gain is the late outputs, half is memory being filled behind the computation. *Page size:* per input a quarter of an expert's rows carries 92 to 97% of its output's energy (7.1 judged this by amplitude and missed it), but which quarter changes with every input, does not persist and does not cluster, and the SSD cannot fetch single rows fast enough. Closed. A coarse copy of every expert in memory has no room in a 3-bit build.
14. **Small trained surrogates (section 16).** A flag for fragile positions is useless even when perfect: a position's loss is built up at earlier positions. Foresight, though, reduces to one number per expert, the energy it will carry over the next 8 tokens: a rule using the true number equals the planned rule. A 5,000-parameter network on the router's scores and the expert's history estimates it well enough for a third to a half of that gain, about a fifth fewer reads at equal energy skipped (simulated on recorded routing, not run on the model).

---

## 1. Survey

All numbers in this section are **[published]** unless marked otherwise. None was measured here.

### 1.1 What the Qwen4 report actually was

**The n-gram table on SSD (fast).**

| Source | What is on the SSD | Hardware | Speed |
|---|---|---|---|
| [Unsloth guide](https://unsloth.ai/docs/models/qwen4) (llama.cpp) | The 20 GB table ("engram"), mapped, `--load-mode mmap --lazy-mode on` | "3-bit GGUFs run on 18GB RAM" | none given for the SSD case |
| [oMLX release notes](https://github.com/jundot/omlx/releases), 0.8.6rc1 | "PLE SSD offload" of the table | M2 Max, memory size not stated | 100.0 to 108.9 tokens/s for one request |
| [mlx-community build card](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp) | 12.8 GB table, "reads only the rows each token needs" | none | memory 35.2 GB, 22.4 GB with offload |
| [dev.to measurement](https://dev.to/aiexplore369zoho/qwen4-35b-a3b-on-a-mac-a-35-gb-local-llm-that-keeps-24-gb-in-ram-and-runs-at-65-to-72-tokens-a-40j6) (llama.cpp) | Table mapped at 10.7 GB, 321 MB resident | M4 Max, 64 GB | 65 to 72 tokens/s, 83 with the draft head on code |
| [gear-report](https://gear-report.com/qwen-4-35b-16gb-mac-test/) | Table on SSD, 2-bit GGUF of 23.4 GB | M4 MacBook Air, 16 GB | 28.4 to 28.9 tokens/s at 4% free memory and 4 GB of swap |
| [mlx-swift-lm PR 708](https://github.com/ml-explore/mlx-swift-lm/pull/708) | File-backed embedding tables, rows gathered on the CPU | M6 mini, 32 GB | peak memory 29.3 to 18.3 GB |

The official material does not say "SSD". The [model card](https://huggingface.co/Qwen/Qwen4-35B-A3B) says the n-gram embeddings add quality "without extra compute or accelerator memory overhead", and the [architecture paper](https://arxiv.org/abs/2608.30320) says the tables are prefetched from host memory. Putting the table on disk is the community's step.

**The experts on SSD (slow).**

| Source | Mechanism | Hardware | Speed |
|---|---|---|---|
| Reddit post of 2026-12-06, seen only through [reposts](https://agihunt.info/p/1a24ba9e3b685574d462c6f7908) **[published, unverified]** | Qwen4 Q4 GGUF (35 GB), experts streamed | M4 Mac, 16 GB | about 10 tokens/s |
| [BigMoeOnEdge issue 837](https://github.com/Helldez/BigMoeOnEdge/issues/837) | Qwen4 Q5, expert cache with 78 to 79% hits | Ryzen 3700X, 48 GB, NVMe | 4.0 to 4.5 tokens/s, against 27 in memory |
| [flash-moe](https://github.com/danveloper/flash-moe) | Qwen3.5-397B, 209 GB, 4 experts a layer read by parallel `pread`, OS page cache only | M3 Max, 48 GB | 4.36 tokens/s |
| [AiiStream](https://discuss.huggingface.co/t/running-qwen3-6-35b-a3b-on-a-8-16-gb-mac-at-15-token-s/182775) | Qwen3.6-35B-A3B, experts on SSD, next-layer prediction | M5 MacBook Air, 16 GB | 15.0 tokens/s |
| [Slotstream](https://raw.githubusercontent.com/carloslfu/slotstream/main/README.md) | Qwen3.8-Flash-Next 125B, about 105 GB | M5 Pro, 48 GB | 20.9 to 23.7 tokens/s |
| [SGLang SSD Expert Pack](https://lmsys.org/blog/2026-08-29-sglang-ssd-expert-pack/) | One aligned block per expert, `O_DIRECT`, no prefetch | RTX 5090, 32 GB RAM | 1.85 to 1.99 tokens/s, 46 to 54% hits |
| [llama.cpp RFC 23324](https://github.com/ggml-org/llama.cpp/discussions/23324) | Expert slot pool with LRU, Qwen3-30B-A3B | M3 Pro, 36 GB | 38.1 in memory, 27.5 with half the slots, 12 with 8 of 128 |

flash-moe also publishes what did not work for it: mmap of expert files (5 times slower), its own LRU cache (slower than the OS page cache), `dispatch_io` (70% slower than `pread`), clustering experts in the file (no gain), and predicting experts from the previous token (25% hit rate, a net loss).

### 1.2 Loading tools

| Tool | Mechanism | Numbers and hardware |
|---|---|---|
| [llama.cpp mmap](https://jart.dev/mmap/) | Tensors point into a read-only shared mapping; no copy | "100x faster" loads, no machine given |
| [llama.cpp direct I/O, PR 18012](https://github.com/ggml-org/llama.cpp/pull/18012) | `O_DIRECT`, aligned reads; now `--load-mode dio` | DGX Spark, 120B model: 110 s with mmap, 10.5 s direct. On an M4 Pro, 20B model cold: 4.2 s without mmap, 6.3 s with |
| [safetensors](https://huggingface.co/docs/safetensors/speed) | 8-byte length, JSON header, raw buffer; no alignment guarantee | gpt2 on CPU: 0.004 s against 0.307 s for PyTorch |
| MLX `mx.load` ([load.cpp](https://github.com/ml-explore/mlx/blob/main/mlx/backend/common/load.cpp), [load.h](https://github.com/ml-explore/mlx/blob/main/mlx/io/load.h)) | Lazy `Load` node per tensor; on evaluation, buffered `pread` in 32 MiB batches on 4 to 16 threads into a shared Metal buffer. No mmap path, no `F_NOCACHE` | see section 2 for what it does here |
| MLX mmap attempts | [PR 4249](https://github.com/ml-explore/mlx/pull/4249) closed unmerged; [discussion 615](https://github.com/ml-explore/mlx/discussions/615) | A 70 GB model on a 64 GB M4 mini through an mmap prototype: 0.025 tokens/s |
| [AirLLM](https://github.com/lyogavin/airllm) | One layer on the GPU at a time, per-layer files | No first-party speed; third-party reports of 13 to 292 s per token **[published, unverified]** |
| [fastsafetensors](https://arxiv.org/abs/2505.23072) | Tensor groups read straight to GPU memory, GDS or `pread` with a bounce buffer | 26.4 GB/s to four A100s from 4 NVMe drives |
| [Run:ai Model Streamer](https://developer.nvidia.com/blog/reducing-cold-start-latency-for-llm-inference-with-nvidia-runai-model-streamer) | Concurrent reads into a CPU buffer while others copy to the GPU | 15 GB model on a 4,000 MiB/s volume: 7.5 s |
| [ServerlessLLM](https://arxiv.org/abs/2401.14351) | Loading-optimised format, `O_DIRECT`, pinned memory, pipelined | 3.6 to 8.2 times faster than safetensors or PyTorch |
| [Metal fast resource loading](https://developer.apple.com/documentation/metal/mtliocommandbuffer) | `MTLIOCommandBuffer.load` reads a file range into a GPU buffer | No throughput published |
| [Hypura](https://github.com/t8/hypura) | GGUF tensors placed across GPU, RAM and NVMe (`F_NOCACHE` + `pread`) | M1 Max 32 GB: Mixtral 8x7B at 2.2 tokens/s |

macOS has no `io_uring` equivalent; the options are thread pools doing `pread`, POSIX aio, or `dispatch_io`. All the server-side loaders above solve a different problem from ours: they load a whole model once, fast. None of them decides which bytes to read per token.

### 1.3 Research on flash and expert paging

| Paper | Idea | Numbers |
|---|---|---|
| [LLM in a Flash](https://arxiv.org/abs/2312.11514) (Apple, ACL 2024) | Predict which ReLU neurons fire, keep a window of recent ones in memory, store a neuron's up-row and down-column together | OPT 6.7B on an M1 Max: I/O per token 2,196 ms naive, 87 ms with all three. Random reads need 32 KiB or more |
| [Cache-conditional experts](https://arxiv.org/abs/2412.00099) (Qualcomm) | Bias the router toward experts already in memory, no training | Miss rate 35% to 16% (Qwen1.5-MoE), 28% to 7% (DeepSeek-V2-Lite); about 2 times the tokens/s on phones |
| [FlashMoE](https://arxiv.org/abs/2601.17063) | Eviction policy trained to imitate Belady | Belady 86% hits against 73% for LRU; +22% tokens/s over LRU on OLMoE, +7% on Qwen3-30B-A3B |
| [HOBBIT](https://arxiv.org/abs/2411.01433) | Predict next layers' experts, mixed-precision fallback | Next-layer top-1 accuracy 96%, about 90% two to three layers ahead |
| [Pre-gated MoE](https://arxiv.org/abs/2308.12066) | Train the gate of block N to choose block N+1's experts | 1.5 times throughput over on-demand |
| [EdgeMoE](https://arxiv.org/abs/2308.14352) | Statistical predictor from the two previous layers; eviction by frequency and layer distance | Experts are 86.5% of memory, 26.4% of compute |
| [MoE-Infinity](https://arxiv.org/abs/2401.14361) | Request-level activation tracing | Under 5% of experts reused within a request for 100-expert models |
| [PowerInfer-2](https://arxiv.org/abs/2406.06282) | Neuron clusters, I/O overlapped with compute | UFS 4.0: 4 GB/s at 512 KB blocks, 450 MB/s at 4 KB |
| [Neuralink / Ripple](https://arxiv.org/abs/2410.19274) (ASPLOS 2025) | Place co-activated neurons next to each other in flash | I/O is 73 to 96% of latency on a phone; 1.49 times end to end |
| [SCONE](https://arxiv.org/abs/2502.01637) (Google) | N-gram embedding tables served from NVMe | A 10M-entry table lookup takes 1.1 ms at batch 1 |

One counterpoint: [Kyung et al.](https://arxiv.org/abs/2508.06978) simulate about 5 to 12 times the energy per token for experts on SSD against memory.

---

## 2. The bottleneck, measured here

### 2.1 The SSD

**[measured]** Read-only on the build's own 20.5 GB `ngram.i8`, file cache bypassed (`F_NOCACHE`, read-ahead off), the file's cached pages dropped before every run and checked with `mincore` after. Spotlight and the security scanner were using 30 to 90% of a core throughout, so read these as lower bounds.

| Block | Depth 1 | Depth 2 | Depth 8 | Depth 32 | Latency at depth 1 |
|---|---|---|---|---|---|
| 4 KB random | 45 MB/s (11k reads/s) | 89 | 311 | 573 (140k reads/s) | 90 µs |
| 16 KB random | 163 MB/s | 312 | 1,055 | 2,237 | 100 µs |
| 64 KB random | 507 MB/s | 934 | 2,072 | 2,831 | 129 µs |
| 256 KB random | 1,568 MB/s | 2,681 | 3,904 | 3,940 | 167 µs |
| 1 MB random | 2,377 MB/s | 4,259 | 4,375 | 4,285 | 441 µs |
| 4 MB random | 3,732 MB/s | 4,296 | 4,417 | 4,543 | 1.12 ms |
| Sequential, 1 thread | 0.46 GB/s at 16 KB, 0.77 at 128 KB, 2.07 at 1 MB, 4.0 at 8 MB, 4.4 at 32 MB | | | | |
| Sequential, 2 to 16 threads | 4.2 to 4.5 GB/s at 1 to 8 MB blocks | | | | |

Three constants summarise it:

- **Throughput ceiling Θ ≈ 4.3 GB/s.** More threads or deeper queues do not raise it.
- **Latency floor λ ≈ 90 to 100 µs** for any read, however small.
- **Rate ceiling ≈ 140,000 reads/s.** A read smaller than about 31 KB (Θ divided by that rate) is limited by the read count; a larger one by bytes.

Two traps found on the way, both **[measured]**:

- `F_NOCACHE` did not keep the cache empty. Sequential reads with read-ahead on, and reads of 8 MB or more, left 65 to 97% of the range cached. My first pass was contaminated this way (random reads showed a mean below the median). `msync(MS_INVALIDATE)` on a read-only mapping drops a file's cached pages without `sudo`; `evict.c` does that.
- The published 5.1 GB/s for this SSD size (a Blackmagic figure, **[published, unverified]**) is above what I measured cold.

### 2.2 Page faults against `pread`

**[measured]**, cold.

| Access | Depth 1 | 8 or 16 threads |
|---|---|---|
| One 16 KB page through mmap, default | 127 µs | 49,000 pages/s (16 threads) |
| One 16 KB page through mmap, `MADV_RANDOM` | 104 µs | 100,000 pages/s |
| `pread` of 16 KB | 100 µs | 102,000 reads/s |
| A page already in memory | 0.2 to 0.5 µs | |
| 1.5 MB chunk copied out of mmap, default | 1.90 ms (0.83 GB/s) | 2.34 GB/s (8 threads) |
| Same with `MADV_RANDOM` | 3.74 ms (0.42 GB/s) | 1.09 GB/s |
| Same after `MADV_WILLNEED` on the range | 0.73 ms (2.17 GB/s) | 4.21 GB/s |
| `pread` of 1.5 MB | 0.51 ms (3.07 GB/s) | 4.46 GB/s |

A single cold fault costs the same as a `pread`. The loss with mmap comes on multi-megabyte ranges, which the kernel faults in pieces: 3.7 times slower than one `pread` at depth 1. This matches flash-moe's published finding.

### 2.3 From file to an array the GPU can use

**[measured]** on 0.70 to 0.74 GB shards of the build, cold unless stated.

| Path | Speed |
|---|---|
| `mx.load` + `mx.eval` | 3.44 to 3.50 GB/s |
| The same, file already in the page cache | 58 GB/s |
| `preadv` with `F_NOCACHE` into NumPy, then `mx.array` | 3.8 to 4.1 GB/s (read 169 to 183 ms, copy 11 ms) |
| `np.memmap` handed to `mx.array` | 0.88 GB/s |
| `pread` of one 1.38 MB record straight into a slot of an existing MLX array | 0.51 ms, no copy, MLX sees the bytes |

On this Mac the Metal buffer is ordinary shared memory, so "to the GPU" costs nothing beyond the read: the copy is 6% of the time at most and can be removed entirely, because `memoryview(mx_array)` is writable in MLX 0.32.4 and a `preadv` can target it. Replacing one expert slice the ordinary way (`w[i] = new` on a 100 MB tensor) took 0.1 to 0.3 ms.

One more fact from an accident **[measured]**: loading the whole build the normal way with today's apps open took the Mac from 78% to 7% free memory and grew swap by 1.7 GB before my guard stopped the process. The loader reads through the page cache, so during a load the bytes exist twice.

### 2.4 Bytes one token touches

**[measured]** from the safetensors headers of `~/models/Qwen4-35B-A3B-MLX-mixed-3-4bit` (`layout.py`).

| Part | Size | Touched per token |
|---|---|---|
| Experts: 40 layers × 256, three projections each | 14.77 GB (84% of the build) | 8 of 256 per layer: 320 experts, **0.461 GB** |
| Everything else in memory (gated delta layers, head, embedding, hyper-connections, attention, shared expert, routers) | 2.30 GB | about 1.76 GB, every token |
| Draft head | 0.43 GB | when drafting |
| N-gram table, on disk only | 20.48 GB + 0.32 GB of scales | 16 rows of 128 bytes: 2 KB |

- One expert is 1,376,256 bytes where its down-projection is 3-bit and 1,507,328 where it is 4-bit.
- In the files an expert is **9 separate ranges**: three weight slices of 393 KB and six scale and bias slices of 33 KB, inside tensors stacked over all 256 experts. Each slice is contiguous and a whole number of 16 KB pages long, but the tensors do not start on page boundaries.
- All 40 routers together are 22 MB and always in memory.

**[measured]** Reading one layer's experts cold (`rounds.c`, 150 rounds each):

| What is read | In parallel | One after another |
|---|---|---|
| 8 experts as the build stores them (72 ranges) | 4.09 ms | 11.85 ms |
| 8 experts as 8 contiguous records | 2.87 ms | 4.53 ms |
| 8 experts as one 11 MB run | 2.62 ms | 2.61 ms |
| 1 expert as stored (9 ranges) | 0.70 ms | 1.47 ms |
| 1 expert as one record | 0.49 ms | 0.49 ms |

### 2.5 The bottleneck as a number

- **Need.** At the in-memory speed measured earlier on this Mac (77 tokens/s, 13 ms a token), the experts alone are 0.461 GB × 77 = **35.5 GB/s**.
- **Supply.** **4.3 GB/s**. The gap is a factor of 8.2.
- **With nothing cached** **[measured rounds, summed]**: 40 rounds × 4.09 ms = 164 ms of reading per token with the build's layout (5.7 tokens/s with computing), 115 ms with one record per expert (7.8 tokens/s). This agrees with the 4 to 10 tokens/s the community reports.
- **Latency share.** In a round that reads all 8 experts as records, 2.56 of 2.87 ms is transfer at Θ; 11% is latency. In a round with one miss, 0.32 of 0.49 ms is transfer; 35% is latency. Over the trace with an LRU cache **[simulated]**, latency is 9% of reading time at a 5% cache and 25% at a 90% cache for the 3-bit build, and 2 to 11% for 8-bit or bf16 experts. Storing an expert as 9 ranges instead of one record adds 43% to a read (4.09 against 2.87 ms).
- **The n-gram table is the opposite case**: 2 KB per token, limited purely by latency, and its row numbers depend only on the last three tokens, so they are known before the pass starts. The project notes record 0.65 ms cold and 0.02 ms warm for a token's 16 rows on this Mac (not re-measured today). It is solved; the experts are not.

So: the model needs **0.46 GB per token**, the SSD delivers **4.3 GB per second**, and the only way to more than about 9 tokens/s is to not read most of those bytes.

---

## 3. What Locals already has, and what is missing

Read from `locals/models/qwen4_moe.py`, `locals/qwen4_fast.py`, `locals/moe.py`, `locals/lm.py`, `locals/convert_qwen4.py` (commit 560f452).

**Pieces that apply**

- **The n-gram table is already an SSD tier.** `NgramTable` reads misses with 16 threads of `preadv` and keeps the last 65,536 rows. It is the fast case of section 1.1, in the engine today.
- **The router runs before the experts are touched.** In `FusedMoe.into` the `_ROUTE` kernel produces the 8 expert indices, and `experts_up` / `experts_down` then take those indices as an argument. Because the kernels address experts by an index into a stacked tensor, a tensor of C slots with a remapped index would work with the kernels unchanged.
- **A per-layer hand-over exists.** `Body.hand_over` calls `mx.async_eval(streams)` after every layer, so the step is already cut into 40 pieces at exactly the points where a read could be waited for.
- **Gate and up projections are fused at load** (`fuse_switch_glu`), so the in-memory layout already differs from the file's. A paged build could store each expert in the fused form the kernels use.
- **Slices are page multiples** (393,216 = 24 pages; 32,768 = 2 pages). A build with one page-aligned record per expert allows direct reads into slots with no copy (section 2.3).
- **The draft head and batching** change what a pass costs from SSD. In memory, the project notes already found that extra rows are not free because each row reads its own experts. From SSD the cost of a pass is the union of its rows' experts. **[measured]** on the trace: consecutive tokens share experts, so a pass of 2 rows touches 79% of 16, 4 rows 62% of 32, 8 rows 48% of 64.
- **A whole pass can run in 5 GB today.** **[measured]** `trace2.py` ran all 8,061 tokens of the trace through the 35B model with only the dense 2.30 GB resident, reading each layer's experts when the layer ran and dropping them after: 30.9 s in all (reading 14.76 GB took 4.5 s at 3.3 GB/s through MLX's loader; computing 25.4 s on plain modules), peak MLX memory 5.8 GB, next-token accuracy 0.998 on a memorised text as a correctness check. That is 260 tokens/s of prompt reading with one sweep of the SSD, because every token rode the same sweep.

**What is missing**

1. A slot table: per layer, C slots instead of 256 experts, with a map from expert to slot applied to the router's indices.
2. A point in the step where the indices are known on the CPU. Today they stay inside one lazy graph per layer. Either evaluate the router first (a GPU round trip per layer), or run assuming hits and redo the layer on a miss.
3. A reader: a thread pool of `pread` with `F_NOCACHE` into slot memory. `NgramTable` has the pattern.
4. An eviction and prefetch policy (section 5).
5. A build layout with one aligned record per (layer, expert). Measured worth: 0.70 to 0.49 ms per miss.
6. Memory accounting: MLX wires what it allocates, and the loader double-buffers through the page cache (section 2.3).

---

## 4. The theory: what transfers and what does not

### 4.1 Red-blue pebbling (Hong and Kung)

The red-blue pebble game ([Hong and Kung, STOC 1981](https://doi.org/10.1145/800076.802486)) puts red pebbles on values in memory (at most S), blue on values on disk, and counts transfers. It is the right frame for this question, and it gives two plain answers.

- **Dense models: the trivial bound is tight.** **[proved]** Every weight is an input of every token's computation. If the weights occupy W bytes and memory S, each sweep of the model must load at least W − S bytes, and running a layer at a time achieves that. So tokens/s ≤ (rows per sweep) × Θ / (W − S). For one stream of a dense 30 GB model on this Mac that is about 0.2 tokens/s, and no cleverness in ordering helps. The only lever is rows per sweep: batches, drafts, forced tokens. The measured 260 tokens/s of section 3 is this formula with 8,061 rows on one sweep.
- **Mixture-of-experts models: the game becomes online.** The graph (which experts feed which token) is revealed as the computation runs. Pebbling a graph revealed step by step, where each step needs k stored values at once, is paging with bundle requests. The known pebbling theorems (the S-partition lemma, bounds for FFT and matrix products, and the hardness results of [Demaine and Liu](https://erikdemaine.org/papers/PebblesRedBlue_SPAA2018/) and [Papp and Wattenhofer](https://arxiv.org/abs/2005.08609)) are about fixed, structured graphs and say nothing further here.

### 4.2 The Sequential NOR paper ("the P = NC theory")

What it proves, from its abstract: on smoothed instances of the P-complete Sequential NOR recurrence, parallel iterations finish in O(log n) rounds above noise 0.7288; an NC algorithm below noise 0.4468 would give P ⊆ BPNC; and a deduction that remembers three values refutes a wrong output in O(D log n) rounds, with a linear lower bound on random block bases conjectured and not proved. It ends: "None of this says anything about P versus NC in the worst case."

**It gives nothing usable for reading weights from an SSD.** Specifically:

- **Its pebble game is a different object.** Section 22 uses the existential 3-pebble game on a formula: pebbles are values a proof search remembers and the cost is rounds. In red-blue pebbling, pebbles are memory cells and the cost is transfers. They share a name and the flavour of a memory-versus-time trade-off (the paper notes that remembering 2m+1 values makes block bases easy while 3 values is conjectured to need linear rounds; here a cache as large as the working set makes reading free). That is an analogy, not a tool. Its potential-certificate lemma is the standard way to prove paging lower bounds too, and nothing specific to it carries over.
- **Its subject is depth, and depth is not our bottleneck.** The paper asks when a chain of dependent steps collapses into few parallel rounds. The analogue here is real: a token is 40 dependent rounds, because layer l's router needs layer l−1's output. But the measurements say the cost is bytes at a fixed 4.3 GB/s, with latency 9 to 25% of reading time. Collapsing rounds would save that slice only. And the model's routers do not collapse: **[measured]** a router applied 1, 2, 4, 8 layers early recovers 87%, 75%, 59%, 42% of the true experts in a guess of 16.
- **One idea is worth borrowing as a model, not as a result.** Smoothed analysis (an adversary fixes the instance, then noise resamples part of it) is a natural way to model expert requests: worst-case paging bounds are far too pessimistic for a trace with 94% reuse within 64 tokens, and a pure probabilistic model ignores the structure. Paging against a restricted random adversary has been studied as the diffuse adversary of Koutsoupias and Papadimitriou (**[published, unverified]**: recalled, not opened today). The paper's techniques (first-moment counts of dependency chains) do not apply to request sequences.

### 4.3 The Space Barrier paper (the theory Locals is built on)

It proves that reachability in graphs with few paths is decidable in space O(log² M / log log M) and turns the proofs into decoding mechanisms for grammar-constrained output. Its cost unit is the **weight stream**: one reading of the model per step. Three things carry over, one with a correction.

- **The unit carries over, corrected.** For a dense model in memory, a pass of m rows costs about one weight stream. For experts on disk, a pass costs the union of its rows' experts. So "a forced span of m tokens costs one stream" becomes "costs 62% of 4 streams of experts at m = 4" **[measured]** on consecutive tokens. Forced text and drafts still pay, less than in memory.
- **Forced chains** (text the grammar decides without the model) remain the cheapest tokens: their experts are read once in a shared pass, and nothing waits on their sampling.
- **The block product** (independent parts of an output decoded in parallel) is the single-request version of rows per sweep, the only lever section 4.1 leaves for dense models.

Its reachability theorems themselves have no bearing on reading weights.

### 4.4 Paging theory

This is where the problem sits. The nearest known results, with what each lacks for our case:

| Result | Says | Gap to our case |
|---|---|---|
| [Belady 1966](https://doi.org/10.1147/sj.52.0078); [Sleator and Tarjan 1985](https://doi.org/10.1145/2786.2793) | Evicting the furthest next use is optimal offline; LRU with C slots is C/(C−h+1)-competitive against an optimum with h | Counts misses; no fetch time, no bundles |
| File-bundle caching, [Qin and Etesami](https://arxiv.org/abs/2011.03212) | A request is a set of l files that must all be cached; deterministic lower bound k−l+1 | Charges per missed request, not per file; no fetch time |
| Integrated prefetching and caching, [Cao, Felten, Karlin, Li 1995](https://doi.org/10.1145/223587.223608); [Albers, Garg, Leonardi 2000](https://doi.org/10.1145/355541.355542) | A fetch takes F time units and overlaps serving; objective is stall time. Aggressive is within min(1 + F/k, 2) of optimal elapsed time; one disk is solved exactly by a linear program | Offline (the whole sequence known); single-page requests |
| Lookahead, [Albers 1997](https://doi.org/10.1007/PL00009158) | Strong lookahead l improves the ratio from k to k−l | Exact lookahead; misses, not stall |
| Learning-augmented caching: [Lykouris and Vassilvitskii](https://arxiv.org/abs/1802.05399), [Rohatgi](https://arxiv.org/abs/1910.12172), [Wei](https://arxiv.org/abs/2005.13716) | With predicted next-arrival times of total error η, competitive ratio about 1 + O(min(√(η/OPT), log k)) | Misses, not stall; single pages; predictions of arrival times, not of sets |
| Independent-reference model, [Aho, Denning, Ullman 1971](https://doi.org/10.1145/321623.321632) | With independent requests, keeping the most probable pages is optimal | **[measured]** false for this trace: the static policy misses 48% where LRU misses 5.6% |
| Layout: [Kou 1977](https://doi.org/10.1137/0206004), consecutive block minimisation | Ordering items so requested sets are few runs is NP-complete | **[measured]** worth 9% here (2.87 to 2.62 ms): experts are large enough that reads are throughput-bound |

All rows are **[published]**; the survey confirmed the learning-augmented and bundle papers from their arXiv text, and the classical ones from memory or later citations.

---

## 5. The problem

### 5.1 Statement

**Objects.**

- L layers, E experts per layer, k chosen per step. Items are pairs (layer, expert); there are LE of them. For Qwen4: L = 40, E = 256, k = 8, LE = 10,240.
- A request sequence B₁, B₂, …: step i belongs to layer ℓ(i) = ((i − 1) mod L) + 1 and requests a bundle Bᵢ of k items of that layer. A token is L consecutive steps.
- A cache of C items.

**Cost model.**

- Step i takes time τ and can start only when step i − 1 has finished and all of Bᵢ is in the cache.
- There is one read channel. Fetching an item occupies it for φ = s/Θ, where s is the item's size; fetches run one at a time. (Measured: parallel reads do not raise Θ.) A fetch that starts on an idle channel pays λ extra.
- A fetched item takes a cache slot from the moment its fetch starts. Any item outside the running step's bundle may be evicted at any time.

**Information.**

- Bᵢ is revealed at the start of step i, with no lead: the router needs the previous layer's output.
- At the start of step i − j the algorithm may also receive a guess Gᵢʲ of m items for step i, which contains a fraction ρⱼ(m) of Bᵢ on average.

**Objective.** Minimise elapsed time per token, Lτ + (stall per token). Tokens/s is its inverse.

**Constants [measured].**

| Constant | Value |
|---|---|
| τ | 0.325 ms (13 ms a token over 40 layers) |
| φ, 3-bit build | 0.34 ms. **F = φ/τ = 1.05** |
| φ, 8-bit and bf16 experts | 0.84 and 1.55 ms; F = 2.6 and 4.8 (sizes scaled from the 3-bit build, not built) |
| λ | 0.15 ms (fitted to the one-record and eight-record rounds) |
| ρ₁(8), ρ₁(16), ρ₁(32) | 0.71, 0.87, 0.94 |
| ρ₂(16), ρ₄(16), ρ₈(16) | 0.75, 0.59, 0.42 |
| Whole bundle inside the guess one layer early | 48% of steps at m = 16, 74% at m = 32 |

So in units of a layer step the problem is: **every step asks for 8 items, and the channel can bring 1.** It runs without stalls only if fewer than 1 request in 8.4 misses and the misses are known early enough to overlap.

### 5.2 The request sequence, on real data

**[measured]** `trace2.py` recorded every router's logits for 8,061 tokens of ten texts: a licence, a man page, Python, C, JSON, Markdown, and four chat exchanges (prose, code, Russian, JSON) whose answers I wrote, since generating them needs the whole model in memory.

- **Use is spread, not skewed.** The 64 most used experts of a layer take 58% of its activations; the entropy of use is 7.4 of 8 bits. Only 136 of 10,240 experts were never used.
- **Use is local in time.** Of a token's experts, 41.8% were used by the previous token at the same layer (chance: 3.1%), 71.7% within 8 tokens, 93.8% within 64, 98.4% within 256.
- **The working set grows slowly.** A text's first 64 tokens touch 37% of all experts, 256 tokens 58%, 1,024 tokens 75%.
- **Router weights are flat.** The 8 chosen experts carry mean weights 0.225, 0.156, 0.129, 0.113, 0.103, 0.096, 0.091, 0.087, so the least important one still carries 9%.

**[simulated]** Miss rates (share of a token's 320 requests) with the ten texts run one after another:

| Cache, share of experts | LRU | Least frequently used | Static top-C, chosen on other texts | Furthest next use (lower bound) |
|---|---|---|---|---|
| 5% | 53.3% | 78.9% | 91.4% | 30.2% |
| 10% | 34.8% | 66.8% | 84.5% | 18.1% |
| 20% | 18.5% | 49.2% | 71.3% | 8.6% |
| 30% | 10.3% | 36.0% | 59.4% | 4.5% |
| 40% | 5.6% | 25.4% | 47.8% | 2.6% |
| 60% | 2.2% | 10.4% | 27.6% | 1.1% |
| 80% | 0.9% | 2.5% | 11.2% | 0.5% |

Recency is the structure; popularity is not. LRU misses about twice as often as the best eviction at every size, which is close to what FlashMoE publishes for other models (73% against 86% hits).

### 5.3 Trivial bounds

**Lower bound [proved].** For any policy, even one that knows the whole sequence,

  time per token ≥ max( Lτ , φ · m\*(C) ),

where m\*(C) is the fewest fetches per token that furthest-next-use eviction makes on the sequence with each bundle written out item by item.

- A schedule for bundles is also a schedule for the item-by-item sequence, so it makes at least m\*(C) fetches.
- Prefetching never lowers the number of fetches below demand paging's optimum.
- Each fetch occupies the single channel for φ, and the steps themselves take Lτ.

**Upper bound [proved].** LRU with fetches on demand takes Lτ + φ·m_LRU(C) + λ·r, where r is the number of steps per token with a miss. By Sleator and Tarjan, m_LRU(C) ≤ C/(C − h + 1) · m\*(h).

**The gap on the trace [simulated]**, in tokens/s:

| Experts | Cache | Demand LRU (upper bound's policy) | Lower bound | Gap |
|---|---|---|---|---|
| 3-bit | 5% = 0.7 GB | 13.1 | 30.4 | 2.3× |
| 3-bit | 10% = 1.4 GB | 17.8 | 50.7 | 2.8× |
| 3-bit | 20% = 2.8 GB | 26.8 | 76.9 | 2.9× |
| 3-bit | 30% = 4.2 GB | 36.8 | 76.9 | 2.1× |
| 3-bit | 40% = 5.6 GB | 47.6 | 76.9 | 1.6× |
| 8-bit | 20% = 7.0 GB | 15.0 | 43.5 | 2.9× |
| 8-bit | 30% = 10.4 GB | 22.9 | 76.9 | 3.4× |
| bf16 | 20% = 12.9 GB | 9.2 | 23.5 | 2.6× |
| bf16 | 30% = 19.3 GB | 14.9 | 44.7 | 3.0× |

The 8-bit and bf16 rows keep τ at its 3-bit value, which flatters them: larger dense weights would also slow computing.

Read the 3-bit 20% row this way: a Mac holding only 2.8 GB of this build's 14.8 GB of experts gets 27 tokens/s with the obvious policy, and the hardware does not forbid 77.

### 5.4 The question

> For bundle requests of size k on a layered sequence, one channel with fetch time F between 1 and 5 steps, and lookahead of j steps with recall ρⱼ(m), find an online policy for eviction and prefetching whose elapsed time is provably within a factor c(F, k, ρ) of max(Lτ, φ·m\*(C)), and determine the best possible c.

Three sub-questions, in order of how sharply I can pose them:

1. **Offline, bundles.** Is minimum elapsed time for bundle requests with fetch time F on one channel computable in polynomial time? For single-page requests it is, by the linear program of Albers, Garg and Leonardi. I did not find the bundle case in the literature **[conjectured open]**.
2. **Online with perfect one-step lookahead.** If Bᵢ₊₁ is known exactly at the start of step i (the case ρ₁ = 1), what is the best elapsed time? This isolates overlap from prediction error.
3. **Online with noisy lookahead.** The same with guesses of recall ρ: a guarantee in the learning-augmented style, equal to the answer of (2) when guesses are right and never worse than demand LRU by more than a constant when they are wrong. The existing learning-augmented results bound misses for single pages with predicted arrival times; stall time, bundles and set-valued guesses are all outside them.

A stochastic version may be easier to solve and closer to the data: model each layer's requests by an LRU-stack distance distribution fitted to the trace, and ask for the **stall-free capacity** C\*(F, ρ), the smallest cache at which elapsed time per token tends to Lτ.

### 5.5 Sanity experiment

**[simulated]** `sim.py` runs the trace through an event simulation of exactly this cost model. Tokens/s for the 3-bit build:

| Cache | Demand LRU | Prefetch on the guess one layer early, top 8 / 16 / 32 | True next bundle known 1 / 2 / 4 steps early, LRU eviction | Lower bound |
|---|---|---|---|---|
| 5% | 13.1 | 14.3 / 14.2 / 14.2 | 17.1 / 17.1 / 16.9 | 30.4 |
| 10% | 17.8 | 20.3 / 20.1 / 20.1 | 25.6 / 26.0 / 26.1 | 50.7 |
| 20% | 26.8 | 31.8 / 30.3 / 30.1 | 41.8 / 44.5 / 46.0 | 76.9 |
| 30% | 36.8 | 43.7 / 39.8 / 39.0 | 56.4 / 60.7 / 63.4 | 76.9 |
| 40% | 47.6 | 54.4 / 49.9 / 47.6 | 66.7 / 70.2 / 72.1 | 76.9 |
| 60% | 61.5 | 68.2 / 67.1 / 63.0 | 73.6 / 75.2 / 75.8 | 76.9 |

What it shows:

- **A crude prefetcher on the router's guesses gains 9 to 19%, and wider guesses do worse.** At 20% cache the top-16 guess raises reads per token from 59 to 81, of which 13 are wasted, and the wasted ones also evict useful experts. This is the same failure flash-moe published.
- **Perfect lookahead with LRU eviction gains 23 to 72%**, and most of it comes from the first step of lookahead.
- **The rest of the gap is eviction.** Even with four steps of perfect lookahead, 20% cache reaches 46 tokens/s of a possible 77, because LRU makes 59 fetches per token where 27 would do.

So the problem as posed is the right one for this data: overlap and eviction each hold about half of the factor, and the naive use of the router's guesses captures little of either. My prefetch policy is one simple rule, not a tuned one; a better rule would do better, and how much better is the question.

### 5.6 Why a better bound becomes tokens/s

Each row of 5.3 is a machine. The 3-bit build with a 2.8 GB expert cache plus 2.3 GB of dense weights is a Mac with about 8 GB; the 8-bit rows are this 24 GB Mac running a build of about 38 GB. In each, a policy within factor c of the bound gets (bound/c) tokens/s, against 27 or 15 for demand LRU.

### 5.7 Problems considered and set aside

- **Disk layout of experts** (which experts sit next to which). NP-complete in general and worth 9% here, because reads are throughput-bound. Giving each expert one aligned record is worth 30% and needs no mathematics.
- **The n-gram table.** Already fast: its requests are known a token ahead.
- **Dense models.** The trivial bound is tight (4.1); only rows per sweep helps.
- **Collapsing the 40 dependent rounds.** Latency is 9 to 25% of reading time; the rest is bytes.

Two levers change the problem rather than solve it, and I did not measure either: letting the router prefer cached experts (published: miss rates halved, but the output changes), and keeping a coarse copy of every expert in memory so a miss lowers precision instead of stalling. *(The first is section 11; the second is settled by the build's sizes in 15.5.)*

---

## 6. What I could not check

- **No end-to-end run from SSD.** Every tokens/s figure in section 5 is simulated from the measured trace and measured read costs. The slot table, the reader and the miss handling do not exist.
- **The trace is teacher-forced on ten texts I chose**, 8,061 tokens, four of them chat answers I wrote. It contains no text sampled from the model, no long single context past 1,024 tokens, no tool-calling agent session, and no batch of unrelated streams.
- **Computing time during reads.** The simulation assumes a step still takes 0.325 ms while the SSD is busy and that the per-layer wait for router indices is free. Neither was measured; the second is probably not free (missing item 2 of section 3).
- **The 8-bit and bf16 rows** use expert sizes scaled from the 3-bit build and the 3-bit computing time. Neither build exists here.
- **SSD numbers under load.** Spotlight and the security scanner were busy during every run; there was no quiet baseline and no repeat on another day. Writes were not measured at all.
- **`MTLIOCommandQueue`** (Metal's own file-to-buffer path) was not tried.
- **Why `F_NOCACHE` still fills the cache for 8 MB reads** was observed, not explained.
- **The survey.** Community tokens/s figures are self-reported. The Reddit post the user probably heard about was seen only through reposts. The M4 Pro 512 GB SSD figure is from a search snippet. Venues of two papers (Pre-gated MoE, AdapMoE) were not confirmed. Classical paging statements (Hong and Kung, Aggarwal and Vitter, Belady, Sleator and Tarjan, Cao et al.) were recalled or confirmed through later papers, not opened. Koutsoupias and Papadimitriou's diffuse adversary is cited from memory.
- **Whether sub-question 1 is open.** The survey found no treatment of bundle requests with fetch time; that is absence of evidence from one search.
- **The offline optimum for bundles.** The lower bound uses furthest-next-use on the item sequence, which is a valid bound and may not be attainable.
- **The Sequential NOR paper** was read at the level of its abstract, Section 22 and the theorem statements of Sections 21 and 22, plus the project notes on the lower-bound attempts; I did not re-read its proofs for this task.
- **One side effect.** My first attempt loaded the whole build, took the Mac to 7% free memory and grew swap from 3.5 to 5.3 GB before the script's guard stopped it. Free memory returned to 79 to 84%; swap in use was 4.7 GB at the end.

---

---

## 7. Addendum, same day: which mathematical task is the real one

Section 5 posed a paging problem and left open whether something larger sits beside it. I tested the alternatives.
The result is a narrower and sharper task than section 5's, a small theorem, and several levers ruled out.

### 7.1 Levers ruled out or priced, all measured or simulated here

**Reading less than a whole expert does not work for this model. [measured]** (`trace3.py`, 5,725 tokens, all 40 layers; error is the change in the layer's expert-block output, relative to its norm, averaged over layers.)

| Shortcut | Error |
|---|---|
| Keep the 256 largest of an expert's 512 hidden rows | 9.7% |
| Keep 128 rows | 23% |
| Keep 51 rows | 39% |
| Drop the weakest of the 8 experts | 13.5% |
| Drop the weakest 2 | 20% |
| Feed the experts only the top 1,024 of 2,048 input directions (fit on other texts) | 63% |

The hidden layer is dense, the router's weights are flat, and the inputs fill their space. So the sparsity trick of "LLM in a Flash", skipping a missed expert, and low-rank inputs are all closed. A token needs its 8 whole experts at every layer. *(Judged again by energy in 15.4: per input a quarter of the rows carries 92 to 97% of an expert's output energy, so the hidden layer is not dense per input. The verdict stands for another reason: the rows that matter change with every input and cannot be fetched apart.)*

**Lossless coding saves about 15%. [measured]** The stored 3-bit codes have an entropy of 2.65 to 2.67 bits (no gain from conditioning on the previous code), and the scale and bias tensors shrink to 65% under zlib. That is exact and modest. Decoding speed was not measured.

**Unrelated streams share almost nothing. [measured]** One sweep serving 8 rows from 8 different texts needs 55.8 distinct experts a layer (87% of 64). Batching agents does not amortise expert reads; each stream brings its own.

**The router's scores do not improve eviction. [simulated]** Ten rules that use the scores of all 256 experts (last time in the top 12 to 32, running mean probability, hybrids) against LRU at a 20% cache: best 17.9%, LRU 18.5%, furthest next use 8.6%.

**A guess keyed by the token is no better than the previous token's experts. [measured]** Recall 41 to 72% by layer for the same token's last occurrence; 46 to 82% for the same bigram, which is available at only 46% of positions.

### 7.2 The order of evaluation: large, and already solved

**[proved]** For a prompt, whose tokens are known, the token-by-layer grid may be evaluated in any order that respects its dependencies. Evaluated a layer at a time, layer l's requests are consecutive, and each distinct expert is fetched once. No order can fetch fewer from an empty cache. (Corrected after writing the proofs, section 10: room for a single expert is enough, because an expert's contribution to a position is an independent term of a sum and experts can be applied one at a time.)

**[measured on the trace]** Expert reads per token with no cache at all:

| Chunk of w tokens, a layer at a time | Experts read per token | Reading time per token |
|---|---|---|
| 1 (token order, what generation forces) | 320 | 109 ms |
| 16 | 116 | 39 ms |
| 64 | 56 | 19 ms |
| 256 | 22 | 7.6 ms |
| 1,024 | 7.5 | 2.6 ms |

So reading a prompt from the SSD costs 43 times fewer bytes per token than generating does, and needs no cache policy. This is the red-blue pebbling view paying off, and the mathematics is trivial. Generation cannot use it: token t+1 needs token t's last layer.

### 7.3 What remains: one distribution

For generation the only free choice is which experts to keep. Here the trace gave a clean structure.

**The model.** Let g be the gap, in tokens, between one use of an expert and its next. Relax the cache to hold C experts on average instead of at every instant. Then:

- A rule that sees only an expert's age keeps it T tokens after each use. Occupancy per use is E[min(g, T)] and a miss happens when g > T. LRU is this rule with one T.
- A rule with foresight keeps an expert exactly when its next gap is at most θ. Occupancy per use is E[g; g ≤ θ] and a miss happens when g > θ.

**It fits. [simulated]** Miss rates from these two formulas, fed the trace's gaps, against the hard-capacity simulations of section 5:

| Cache | Formula, one T | LRU simulated | Formula, foresight | Furthest next use simulated |
|---|---|---|---|---|
| 10% | 33.3% | 34.8% | 17.8% | 18.1% |
| 20% | 18.1% | 18.5% | 8.0% | 8.6% |
| 30% | 9.9% | 10.3% | 4.1% | 4.5% |
| 40% | 5.5% | 5.6% | 2.3% | 2.6% |
| 60% | 2.1% | 2.2% | 0.9% | 1.1% |

Both policies are functionals of the gap distribution alone, to within 1.5 points.

**The price of foresight. [proved, in the relaxed model]** If P(g > x) = x^(−α) with 0 < α < 1, then at equal occupancy

  misses without foresight / misses with foresight = α^(−α/(1−α)),

which rises from 1 at α = 0 to e = 2.718 at α = 1. (Corrected in section 10: the same formula, written α^(α/(α−1)), holds for α > 1 too and is then above e, so the ceiling of e is for heavy tails only. It compares a single holding time with the best rule with foresight; a rule without foresight that mixes two holding times can do slightly better at very small caches.)

- Proof: E[min(g, T)] = 1 + (T^(1−α) − 1)/(1−α) and E[g; g ≤ θ] = α(θ^(1−α) − 1)/(1−α). Equal occupancy for large T gives θ = T·α^(−1/(1−α)), and the miss ratio is (θ/T)^α.
- On the trace the gaps are heavy-tailed with a local exponent rising from about 0.4 to 0.9 (quartiles 1, 2, 11 tokens; 90% at 41; 99% at 487). The formula then gives 1.8 to 2.6, and the measured ratio is 1.9 to 2.4.
- FlashMoE's published figures for other models (73% hits for LRU, 86% for Belady) are a miss ratio of 1.93.

So the factor of 2 between LRU and the best eviction is not an accident of this trace or a weakness of LRU. It is what knowing the future is worth when gaps are heavy-tailed, and it is below e whenever the tail exponent is below 1.

**Side information. [simulated, in-sample]** If the holding time may depend on something known at the time of use, the optimal rule holds an expert while the conditional hazard of its gap exceeds a price. Two cheap features:

| Cache | One T | T by uses in the last 64 tokens | T by router rank | Both | Foresight |
|---|---|---|---|---|---|
| 10% | 33.3% | 29.7% | 32.9% | 29.6% | 17.8% |
| 20% | 18.1% | 15.9% | 17.9% | 15.8% | 8.0% |
| 30% | 9.9% | 8.9% | 9.7% | 8.9% | 4.1% |
| 40% | 5.5% | 5.3% | 5.4% | 5.3% | 2.3% |

Recent frequency recovers about a tenth of the misses at small caches; router rank adds nothing to it. The raw signal is there (an expert used 16 or more times in the last 64 tokens is used again within 16 tokens 96 to 99% of the time; one not used before, 40%), but the gaps that matter are the long ones, and those are the hard ones to call.

### 7.4 The mathematical tasks, in order

1. **The mean-field limit.** Prove that for bundle requests with a hard capacity, LRU and furthest-next-use converge to the two threshold formulas as the number of experts grows. For LRU with single requests this is the Che approximation (**[published, unverified]**: recalled, not opened). I did not find it for furthest-next-use or for bundles **[conjectured]**. The tools are density recursions, monotone couplings and concentration over blocks, which are the tools of the Sequential NOR paper. This is the one place where that paper's methods, not its theorems, transfer.
2. **The optimal rule with side information.** Show the conditional-hazard index rule is asymptotically optimal among online rules. This is a restless-bandit problem; Whittle's relaxation is exactly the average-occupancy model above and gives a lower bound on every online rule (**[published, unverified]**: Whittle 1988, Weber and Weiss 1990, recalled).
3. **The predictability of gaps.** How much does the model's own state at the time of use say about the next gap? Through the formula of task 2, any predictor's worth in fetches can be computed from its conditional gap distributions before anything is built. The ceiling is a factor below e; cheap features reach about 1.1. This is the only place a new idea could still move the number, and it is as much an empirical question about the model as a mathematical one.
4. **Stall time.** Carry the formulas into section 5's cost model. The stall-free cache (misses at most 11.9% for the 3-bit build) is about 28% of the experts without foresight and about 16% with it.

Section 5's question stands, with its open part now located: eviction is governed by the gap distribution, and overlap by one step of lookahead.

### 7.5 What this addendum did not check

- The relaxed formulas were fitted and compared on the same trace; the side-information thresholds were chosen in-sample.
- The Pareto statement is exact only for a pure power law; the trace's gaps are not one.
- Partial-read errors are per layer and one layer deep. I did not measure what a 10% error per layer does to the output text.
- The input-subspace basis was fit on 3,374 tokens; a larger sample would capture somewhat more.
- No learned predictor of gaps was trained.

---

## 8. Second addendum: is the solution already in the two papers?

The user asked for a problem whose solution gives a dramatic speedup, or better, an algorithm already inside the
Sequential NOR proofs, and asked to check the Space Barrier paper (arXiv 2610.09139) again for use with the SSD.
I re-read the Space Barrier paper in full (local PDF) and ran the Sequential NOR iteration on Qwen4.

### 8.1 Where a dramatic factor exists at all

**[simulated on the trace]** Expert reads per token for a text whose tokens are known, at the same cache size, in two orders of evaluation (`order.py`, six texts of 1,024 tokens, cold start):

| Cache | Token by token | A layer at a time, chunks of 64 | Chunks of 1,024 | Best gain |
|---|---|---|---|---|
| 256 experts (0.4 GB) | 320 | 57 | 7.5 | 43× |
| 512 (0.7 GB) | 174 | 57 | 7.5 | 23× |
| 1,024 (1.4 GB) | 114 | 57 | 7.5 | 15× |
| 2,048 (2.8 GB) | 61 | 57 | 7.5 | 8× |
| 4,096 (5.6 GB) | 19 | 19 | 7.5 | 2.5× |

So a token whose identity is known before it is computed costs 7.5 to 70 reads, and a token that must be generated costs 114 to 320 at caches up to 10%. That ratio is the only dramatic factor I found, and it grows as the model outgrows memory. Batched prompt reading in existing engines is already layer order; what is new is asking how many output tokens can be made known.

### 8.2 The Sequential NOR algorithm, run on Qwen4

The paper's parallel iterations (prefix-Jacobi and its relatives) guess the whole trace, apply the update to every position at once, repeat until nothing changes, and are never wrong because a fixed point is the trace. The same scheme applies to greedy decoding: guess a window of future tokens, run the model on all of them in one pass, replace each guess by what the model outputs there, repeat. The fixed point is exactly the greedy text. This scheme is known for language models as Jacobi decoding: [Santilli et al. 2023](https://arxiv.org/abs/2305.10427) prove it gives the greedy output in at most as many iterations as tokens, for any first guess, and measured plain parallel Jacobi slower than sequential decoding (0.66 to 0.88 times) **[checked]**. [Lookahead decoding](https://arxiv.org/abs/2402.02057) adds a pool of n-grams from the iterates and reports 1.5 to 2.3 times at 56 to 120 times the arithmetic per step **[checked]**.

**[measured]** `jacobi.py`, 48-token windows after six chat prompts, blank first guess, every pass a layer at a time from the SSD:

| Task | Rounds for 48 tokens | Tokens per round | Unverified positions already right |
|---|---|---|---|
| Prose | 46 | 1.04 | 5% |
| Code | 43 | 1.12 | 5% |
| JSON | 48 | 1.00 | 4% |
| Copy a function with one rename | 48 | 1.00 | 7% |
| Russian story | 46 | 1.04 | 2% |
| List of primes | 37 | 1.30 | 18% |
| The copy task, first guess taken from the prompt | 1 | 48 | |

- **The iteration is not a solution.** From a blank guess it advances about one token per round, which is sequential decoding at 48 times the work.
- **The paper's own theory says why.** Its fast cases need dependency chains to be cut often: positions whose value does not depend on their predecessor. In decoding only 2 to 7% of positions come out right while their prefix is still wrong. That is the regime where the paper proves its iterations need nearly linear rounds, and where it shows a fast algorithm for every instance would give P ⊆ BPNC.
- **What the paper does contribute is the check.** The last row is the same algorithm with a good first guess: 48 tokens confirmed in one pass, with the output identical to greedy decoding. The fixed-point test is what makes guessing safe.

**[simulated from that run]** Reads per output token for the 48-token copy span, same cache, generated token by token against verified in one layer-order pass: 320 against 70 at 256 experts, 221 against 70 at 512, 139 against 70 at 1,024, and no gain (67 against 70) at 2,048.

### 8.3 The Space Barrier paper, read again for the SSD

- **Its space bound does not apply to weights.** The theorems are about deciding reachability in a graph with few paths in little memory, and the mechanism "recompute rather than store" removes a table that is a function of the grammar. Weights are not a function of anything smaller: the stored codes carry 2.66 of their 3 bits (section 7.1). Nothing can be recomputed instead of read.
- **Its accounting is exactly the right one, and it matters more on the SSD.** The paper's closing sentence is that an output needs as many weight streams as it has decisions. In memory a forced token saves one stream of 7 to 15 ms. On the SSD a decision costs 114 to 320 reads and a known token 7.5 to 70.
- **Two of its theorems produce tokens that are certain before the model runs.** Forced chains (Theorem 8(3)) are text the grammar leaves no choice about; the paper reports about 30% of a JSON output **[published by that paper, not measured here]**. Independent blocks (Theorem 7, mechanism 5) decode the values of an object as parallel rows and then confirm the assembled draft in one pass; it reports 1.4 to 1.8 times fewer weight streams with identical output.
- **A caution measured here:** rows from the same text 64 or more tokens apart share experts only partly (8 rows need 65% of 64 distinct experts a layer), so parallel blocks are cheaper from the SSD than separate tokens, but less than in memory.
- **It frees memory.** A grammar in 3 MB instead of 77 MB to 1.5 GB is up to a thousand more experts in the cache.

### 8.4 The problem, restated

Let the output be a₁, a₂, …. A pass takes the last confirmed token and w − 1 guessed tokens, evaluates them a layer at a time, and confirms the model's own next token plus every guess up to the first wrong one. With ρ(w) the reads per row of such a pass (**[measured]**: 320, 199, 154, 116, 56, 22, 7.5 for w = 1, 4, 8, 16, 64, 256, 1,024 with no cache) and guesses right independently with probability p,

  reads per confirmed token = w·ρ(w)·(1 − p) / (1 − p^w).   **[proved]** (the confirmed count is 1 + p + … + p^(w−1); this is the capped-geometric count of [speculative decoding](https://arxiv.org/abs/2211.17192), Leviathan et al. 2023 **[checked]**, with the read cost ρ(w) in place of a time cost)

Minimised over w **[computed from the measured ρ]**:

| Guess accuracy p | Best window | Reads per token | Against 320 (no cache) | Against 174 (5% cache) |
|---|---|---|---|---|
| 0.8 | 4 | 270 | 1.2× | worse |
| 0.9 | 8 | 216 | 1.5× | worse |
| 0.95 | 16 | 166 | 1.9× | same |
| 0.99 | 256 | 62 | 5× | 2.8× |
| 0.999 | 1,024 | 12 | 27× | 15× |
| 1 (known text) | 1,024 | 7.5 | 43× | 23× |

**The problem is therefore: produce guesses that are right with probability at least about 0.97, for as many output tokens as possible, at a cost small next to a pass.** A draft head that agrees with the model 80 to 90% of the time, which pays in memory, does not pay from the SSD. Sources that reach the threshold: the prompt itself, text a grammar forces (certain, by the Space Barrier theorem), text copied from the context (one measured case: 48 of 48), and parallel blocks.

**What no formulation will give [conjectured, with the evidence above].** A method that makes freely generated text cheap from the SSD without a good guesser would be a fast parallel algorithm for a deep sequential computation. The Sequential NOR paper is the reason not to expect one in general, and the measurement in 8.2 says this model's text is no exception.

### 8.5 Not checked

- The share of tokens that are prompt, forced, copied or free in a real agent session. This number decides the size of the gain and was not measured.
- Forced-chain share (30%) and block decoding (1.4 to 1.8×) are that paper's figures on Qwen3.5-2B and 4B; not re-measured, and not on Qwen4.
- Guess accuracy is not independent across positions in practice; the table assumes it is.
- The Jacobi run used six prompts, one window each, greedy decoding only. Sampling at a temperature was not considered.
- Windows with a cache were not optimised; the table uses ρ(w) without a cache.

---

## 9. Third addendum: the fundamental barriers

The user asked for the fundamental barriers and real bottlenecks, formalised in complexity theory, with the closest
known problem named for each, taking the FlashAttention paper as the model. Citations in this section are marked
**[checked]** where a survey agent read the paper's text this session, **[checked at second hand]** where it read a later paper's restatement, and **[recalled]** otherwise; see 9.7.

### 9.1 What FlashAttention teaches, and the model it suggests

[FlashAttention](https://arxiv.org/abs/2205.14135) observed that attention on a GPU is limited by traffic between slow memory (40 to 80 GB at 1.5 to 2 TB/s on an A100) and fast memory (192 KB per processor at about 19 TB/s), not by
arithmetic. It reordered the same exact computation into tiles so each block is loaded once. **[checked]** Its Theorem 2: for sequence length N, head dimension d and fast memory M with d ≤ M ≤ Nd, standard attention needs Θ(Nd + N²) accesses to slow memory and the tiled algorithm Θ(N²d²/M); its Proposition 3 says no algorithm does better for all M in that range. [Saha and Ye](https://arxiv.org/abs/2402.07443) **[checked]** then worked in the red-blue pebble game and proved the tiled algorithm optimal for M ≥ d², with a different optimum, Θ(N²d/√M), below that. The same lens applies here at two levels at once:

| Boundary | Channel | Weights that cross it per token |
|---|---|---|
| Memory to GPU (Locals today) | about 150 to 230 GB/s (project notes) | about 2.2 GB: 1.76 GB dense and 0.46 GB of experts |
| SSD to memory | 4.3 GB/s **[measured]** | the experts not in memory |

**The sweep model.** Weights sit on the slow side. One *sweep* brings a set of weights across once and may apply them to many rows (token positions) at the same time. Then

  time ≈ Σ over sweeps of (bytes the sweep brings across) / bandwidth.

Two quantities govern everything:

- **Depth:** how many sweeps the output needs. A sweep is a parallel round with as many processors as rows, so this is parallel time. On a bandwidth-bound machine the P versus NC question is literally the question of speed.
- **Footprint:** how many bytes one row forces across. For a dense layer it is the whole layer, shared by all rows of the sweep. For experts it is 8 of 256 per layer, shared only by rows that pick the same experts.

### 9.2 Barrier 1: depth

**Closest known problem.** Computing the T-th iterate of a function with few rounds of parallel queries; in communication complexity, pointer chasing, which costs O(k log n) with k rounds and Ω(n − k log n) with k − 1 ([Nisan and Wigderson](https://doi.org/10.1137/0222016), **[checked at second hand]**); in the random-oracle model, a chain of T hash evaluations cannot be produced in T − 1 rounds except with negligible probability (Cohen and Pietrzak 2018, **[checked at second hand]** through [Blocki, Lee, Zhou](https://arxiv.org/abs/2006.10972)); in the large, the evaluation of a P-complete recurrence, which is what the Sequential NOR paper studies.

**Statement [proved, oracle model].** Let the next token be a random function of the prefix with values in a vocabulary of size V. After R sweeps of at most B rows each, the expected number of confirmed tokens is at most R·(1 + B/V).

- Proof (in full in the note of section 10, Theorem 16): every token confirmed beyond one per sweep needs a row whose prefix contained a token not yet computed when the row was chosen and which turned out right. Such a guess is right with probability at most 1/V whatever the algorithm has seen, since the function is random, and there are at most R·B rows. (My first version of this statement bounded each sweep separately and overlooked guesses made in earlier sweeps; the total form is the correct one.)
- With V = 248,320 the bound is one token per sweep for any practical B.
- This is the elementary case of the random-oracle result cited above, restated for decoding.

So more than one token per sweep is never a property of an algorithm alone. It is a property of how predictable the model's own output is to something cheaper.

**The guessers, measured on this model.**

| Guess from | Tokens confirmed per sweep | Source |
|---|---|---|
| Nothing (Jacobi iteration from a blank window) | 1.0 to 1.3 | **[measured]** section 8.2 |
| The model's own output layer applied after layer 20 / 30 / 38 / 39 of 40 | agrees with the full model 2% / 10% / 66% / 79% of the time | **[measured]** `exit.py`, 4,467 tokens |
| The model's trained draft head | 2.3 (prose) to 3.1 (code) | measured earlier on this Mac, project notes |
| Text copied from the prompt | 48 of 48 in one case | **[measured]** section 8.2 |
| Text a grammar forces | all of it | Space Barrier paper, Theorem 8(3) |
| A diffusion model's canvas (ZAYA1.5-8B) | 5.5 to 6.2 of 7 on code and JSON, 0.9 on prose | measured by a sibling session on this Mac |

The early-exit row is new and negative: the token is decided in the last two or three layers, so no shallow part of the network can run ahead of the rest. (A trained exit head might do better than the model's own output layer; that was not tried. The published method of this kind, [LayerSkip](https://arxiv.org/abs/2404.16710), needs the model trained or fine-tuned for it **[checked]**.)

### 9.3 Barrier 2: footprint

**Closest known problem.** Online matrix-vector multiplication with preprocessing, counted in cells read (the cell-probe model): preprocess W, then answer W·x reading as few stored cells as possible, with any redundancy on disk.

- The conjecture that n products with an n × n Boolean matrix need n^(3−ε) time in total is about time ([Henzinger, Krinninger, Nanongkai, Saranurak 2015](https://arxiv.org/abs/1511.06773), **[checked]**).
- In the cell-probe model, where only reads count, it fails for Boolean matrices: a structure of O(n²) space, the matrix plus n^(7/4)√w extra bits, answers every query with O(n^(7/4)/√w) probes in the worst case ([Larsen and Williams 2017](https://arxiv.org/abs/1605.01695), Theorem 1.3, **[checked]**). So with only reads counted, a product can cost polynomially less than the matrix, with almost no redundancy.
- For a matrix over a finite field F, any structure of S cells of w bits needs Ω(min{n·lg|F| / lg(Sw/(n²·lg|F|)), n²·lg|F|/w}) probes ([Clifford, Grønlund, Larsen 2015](https://arxiv.org/abs/1504.01836), Theorem 3, **[checked]**). That is close to the whole matrix only for enormous fields. For a small alphabet such as 3-bit weights it is about n/lg(S/n) probes: near the size of the output, a factor of about n below the matrix.
- On the upper side for small alphabets I know only logarithmic savings, and those are in arithmetic, not in reads (Liberty and Zucker's mailman algorithm; Williams 2007; both **[recalled]**, the survey could not open them).

So it is **open** whether a quantised expert can be applied to a vector while reading asymptotically less than all of it, and proving it cannot would be a cell-probe lower bound stronger than any known. Two things are certain:

- **[proved]** If the disk stores the weights themselves (in any order, with any replication, without coding), exact W·x for an x with no zero coordinate needs every entry: an entry not read multiplies a nonzero coordinate.
- **[measured]** For this model the practical shortcuts fail (section 7.1): the hidden layer is dense, the inputs fill their space, and lossless coding saves 15%.

This barrier is what a mixture-of-experts model and an n-gram table are designed around. Qwen4's n-gram table holds 20 of the model's 57 billion parameters and costs 2 KB per token, because its parameters are *indexed* by a hash of the input and not *multiplied* by it.

### 9.4 Barrier 3: replacement

**Closest known problem.** Paging: Belady's rule offline, the competitive analysis of Sleator and Tarjan online.

**Statement [proved].** An exact decoder that evaluates each position only with its true input must work in token order (position t+1 needs the token sampled at t). For any such decoder with room for C experts, over T tokens,

  fetches ≥ F + #{gaps not among the shortest whose lengths sum to at most C·T},

where F is the number of distinct experts used and a gap is the number of tokens between two successive uses of one expert.

- Proof: a use is not followed by a fetch only if the expert stays in memory for its whole gap, which occupies one of C places for that many tokens. Over T tokens there are C·T place-tokens. The number of gaps that fit is largest when the shortest are taken.

**[measured against simulation]** The bound is within a tenth of the best possible eviction at every size:

| Cache | Lower bound | Furthest next use, simulated | LRU, simulated |
|---|---|---|---|
| 5% | 28.4% | 30.2% | 53.3% |
| 10% | 17.0% | 18.1% | 34.8% |
| 20% | 7.9% | 8.6% | 18.5% |
| 30% | 4.0% | 4.5% | 10.3% |
| 40% | 2.3% | 2.6% | 5.6% |

So for free generation from the SSD the floor is known to within 10%, and it is a property of the gap distribution. Section 7.3 gives what foresight is worth (a factor below e).

### 9.5 Where a barrier is absent, and the one tiling there is

- **Known tokens.** Barrier 1 does not apply, and tiling the token-by-layer grid a layer at a time is optimal (section 7.2): 2.5 to 43 times fewer reads at equal cache (section 8.1). This is the direct analogue of FlashAttention's tiling.
- **Dense models on a slow tier.** A sweep costs the same for one row or hundreds, so wide trees of guesses are almost free; this is where large published gains from speculation with offloaded weights come from **[recalled: Sequoia, about 10 times]**.
- **Mixture-of-experts models, by contrast, are footprint-bound, and the two savings do not compose. [computed from measured numbers]** A sweep of all experts is 14.1 GB, 3.5 s; a token in token order at a 5% cache is 59 ms. A sweep would have to confirm 59 tokens to break even. The architecture has already spent the saving that speculation would otherwise buy.

### 9.6 Which problem to attack

| Problem | Is it the bottleneck? | Can it be attacked? |
|---|---|---|
| Barrier 3 and the order of evaluation, as a theory of the I/O complexity of mixture-of-experts inference | Yes, for everything the SSD does | Yes. The pieces exist: optimal tiling for known tokens, the forced-order lower bound within 10% of optimal, the mean-field formulas, the price of foresight, the threshold for guessing. It is a paper in the style of the analysis of FlashAttention. Its ceiling for free text is a factor below e. |
| Barrier 1, depth | Yes, at both boundaries. It also limits Locals in memory today | Only through guessers. No algorithm exists without one (9.2), and three natural ones are measured: blank iteration and early exit fail, the draft head gives 2.3 to 3.1. |
| Barrier 2, footprint | Yes | Not with known techniques: a positive answer needs an algorithm nobody has, and a negative one a lower bound nobody can prove. |
| A model built for the slow tier: parameters that are indexed, not multiplied | It removes barrier 2 by design | It is a question about architectures and training, not about an inference engine. The right theory for it is the cell-probe model: a model on disk is a static data structure, a token is a query, and the cost is the number of probes. One published instance beyond Qwen4's table: [Memory Layers at Scale](https://arxiv.org/abs/2412.09764) adds up to 128 billion parameters as a trainable key-value lookup read through the top few keys, and reports the layers "almost entirely memory bandwidth bound" **[checked]**. |

My recommendation is the first row as the mathematics to write now, and the last row as the direction if the aim is a new frontier: the existing complexity theory of data structures says what can be computed with few probes, and Qwen4's table shows the idea already works for a third of a model's parameters.

### 9.7 Not checked

- Citations marked **[recalled]** were not opened this session (Sequoia; Liberty and Zucker; Williams 2007). Those marked **[checked at second hand]** rest on a later paper's restatement (Nisan and Wigderson; Cohen and Pietrzak). The survey tool summarises pages, so **[checked]** statements are close paraphrases, not verbatim theorems.
- FlashAttention's Proposition 3 is quantified over all M at once; it is not a lower bound for each M separately. Saha and Ye's small-cache optimum holds for algorithms that use standard matrix multiplication.
- The oracle-model statement in 9.2 is about a random next-token function; real models are not random, which is exactly the point of the table that follows it.
- The early-exit measurement applies the model's own final mixer and output layer to earlier layers. A trained exit head was not tried.
- The draft-head and diffusion rows are measurements from earlier sessions, not repeated today.
- The lower bound of 9.4 is compared with simulation on one trace of 8,061 tokens.
- Long-context attention is a second store of the same kind (the indexer picks 512 groups of keys per attention layer per token). Its locality was not measured; the trace texts are shorter than the 2,048-token budget below which attention is plain.

---

## 10. The theory, written out

The note [io-theory/moe-io.pdf](io-theory/moe-io.pdf) (source `io-theory/moe-io.tex`) states the model and proves the
results of sections 7 to 9 in full. It follows the plan of the FlashAttention analysis: a two-level memory model, the
optimal order of evaluation with a matching lower bound, and measured tables. Its contents:

| Result | Statement |
|---|---|
| Theorem 3 | Reading known text: the fewest fetches is the number of distinct experts used, with room for one expert. |
| Theorem 4 | With room for only A positions' activations: blocks of A are optimal up to a factor close to 2 when the cache is small (1.7 to 2.4 on the trace). |
| Lemma 6, Theorem 7 | Generation: the order is forced, and fetches are at least F + G − K(C·N), computed from the gaps. On the trace it is 6 to 11% below the rule of evicting the furthest next use. |
| Proposition 8 | LRU against the optimum with less room, with the correction for the order inside a cell. |
| Proposition 11, Theorem 13 | Averaged model: thresholds are optimal with foresight, and without it when hazard rates decrease; for power-law gaps a constant holding time misses α^(α/(α−1)) times more often. |
| Proposition 15, Theorem 16 | Guessing: cost per confirmed token; a random next-token function gives at most R(1 + B/V) tokens in R passes. |

Writing the proofs changed three earlier claims, now corrected in place above: one expert of room suffices for reading (7.2);
the ceiling of e on foresight is for tail exponents below 1 (7.3); and the oracle bound is over all passes together (9.2).
The note was checked by one automated referee pass that was told to find errors. It brute-forced small instances of the blocks theorem and the floor, simulated the random-function game, checked the power-law formula numerically and recomputed the tables with its own code. It found no theorem false in its main claim; it found one false sentence in the LRU proposition, a false remark about block length, an imprecise time lemma, and several table entries that were rounded or incomplete. All are corrected; the list is in `io-theory/referee/FINDINGS.md`. The note has not been read by a person.

One fact about the data came out of that pass: the trace stores router scores as 16-bit floats, and in about a third of the cells the eighth and ninth scores are equal. Which of the two the model itself picked is not in the trace. Recomputing with another tie rule moves the tables by at most 0.2 fetches per token, so the conclusions stand, but every trace-based number in this report carries that caveat.

---

## 11. The target: reads against quality

Sections 7 to 10 fix what exact generation costs. The user asked for the breakthrough target in mathematical form. It
has to lie outside exactness, because inside it the floor is proved. The one change I found with a real slope keeps the
weights and lets the router prefer experts that are already in memory.

### 11.1 Definition

A *soft schedule* applies, at each layer and token, any 8 experts of the layer in place of the router's 8, weighted by the
router's own probabilities renormalised. Its distortion δ is the increase in log-loss per token over the exact model on
real text. The **I/O rate-distortion function** R_C(δ) is the fewest expert reads per token of any soft schedule with
room for C experts and distortion at most δ.

- **[proved]** R_C is nonincreasing in δ and C, convex in δ if the schedule may be chosen per text, and R_C(0) is at most the exact optimum of section 9.4.
- **[proved]** Adding a constant β to the scores of experts in memory and taking the top 8 minimises, for one cell, its reads plus 1/β times its regret in log-probability. This is the training-free cache-aware routing published by Qualcomm, read as the one-step-optimal rule of a Lagrangian.

### 11.2 The measured curve

*(Superseded by section 12.1, which uses 21,842 tokens. The log-loss column below has a standard error of about 0.02, so its first two rows do not differ from each other.)*

**[measured]** `soft.py`, `soft2.py`: every pass through the real model, a layer at a time, five texts read with their true tokens (1,898 tokens), LRU with 26 experts kept per layer (a tenth).

| Bias β | Reads per token | Log-loss increase (exact: 1.139 nats) | Same top token | Experts changed per cell | Tokens/s, reads waiting |
|---|---|---|---|---|---|
| 0 (exact) | 103.8 | 0 | 100% | 0 | 21 |
| 0.25 | 56.1 | +0.005 | 92.0% | 1.3 of 8 | 31 |
| 0.5 | 31.9 | +0.054 | 89.6% | 2.1 | 42 |
| 0.75 | 19.5 | +0.071 | 86.4% | 2.8 | 51 |
| 1.0 | 12.0 | +0.147 | 83.6% | 3.4 | 59 |

- Single-layer runs of the same experiment move the log-loss by up to ±0.015 at random. So +0.005 is indistinguishable from zero and +0.054 is about three such steps: **the first halving of reads is free at this resolution, and each further halving costs a few hundredths of a nat.**
- "Same top token" is a harsh measure: the smallest bias tried (0.1) already changes it at one position in twenty.
- Other cache sizes (512-token texts): with 5% kept, biases 0.25 to 1.0 give 100, 64, 41, 26 reads for +0.018, +0.039, +0.069, +0.159; with 20% kept, 27, 14, 9, 6 reads for −0.002, +0.029, +0.070, +0.104.
- The tokens/s column is 13 ms of computing plus 0.34 ms per read; it is 77 with everything in memory. Nothing was run end to end.

**What did not lower the curve [measured].**

- **A bias that grows with depth.** Biasing one layer alone costs about ten times less divergence in the last ten layers than in the first. But schedules that push late layers harder are worse than a uniform bias with the same reads (+0.17 at 21.5 reads against +0.07 at 19.5). The loss is convex in the bias; a large bias anywhere is expensive.
- **A bias in probability instead of log-probability:** the same curve (26.5 reads at +0.048, 11.4 at +0.156).
- **A larger bias after tokens the model expected:** worse than uniform (18 reads at +0.13).
- **Using what is in memory now and reading the true experts for later** (no waiting at all): 73% same top token at a tenth kept, 65% at a twentieth. Not viable at small caches. *(With the important experts still waited for, it is half of the gain of 15.3.)*

**Where the loss sits [measured].** At β = 0.75 the worst 5% of positions carry 52% of the divergence from the exact output, the worst 10% carry 72%, the worst 25% carry 93%.

### 11.3 The target

*(Revised in section 12.7 after measuring what foresight is worth and proving a floor for schedules that skip experts.)*

With a tenth of the experts in memory, 12 reads per token is 4 ms of reading against 13 ms of computing: the SSD stops limiting speed. The simple rule reaches 12 reads at a loss of 0.15 nats, and loses nothing measurable only down to 56 reads.

> **Target.** Find soft schedules, or prove none exist, with R_C(δ) ≤ 10 reads per token at δ ≤ 0.01 nats, for C a tenth of the experts. That is five times below the proved floor of exact generation (54 reads) and five times below the measured curve at that loss.

In plain terms: a model ten times larger than its expert memory, at in-memory speed, for 1% of log-loss.

Three problems stand between the measured curve and the target:

1. **The best soft schedule for given scores.** Choose the experts and the evictions jointly over the whole sequence, not one cell at a time. Paging where any one page of a set serves a request is NP-hard offline (Epstein, van Stee, Tamir, **[published, unverified]**); here a cell needs 8 experts with utilities. A lower bound by Lagrangian relaxation decomposes over experts and would say how much the myopic rule leaves. I could not compute it today: there is no linear-programming library in the environment, and installing one needs your yes.
2. **A converse.** Nothing bounds R_C(δ) from below for δ > 0. That needs a relation between a schedule's regret and the output's loss. Two facts it must explain are measured: the loss is convex in the bias, and it is concentrated on a tenth of the positions.
3. **The fragile positions.** If the positions that carry the loss could be recognised before they are computed, reads could be spent there and saved elsewhere. The one signal I tried does not recognise them.

One connection to the Sequential NOR work is real here. A soft schedule replaces some of the model's expert choices by others of nearly equal score: it is noise in the model's pointers. The table's fifth column is the noise rate. The model loses nothing measurable when 16% of its expert choices are replaced, and 0.15 nats when 42% are. Smoothed analysis perturbs pointers in the same way; a theory of how much pointer noise a trained network tolerates would be the converse of problem 2. None exists that I know of.

### 11.4 Not checked

- 1,898 tokens of five texts, read with their true tokens. Generated text, where a changed token changes everything after it, was not tested.
- Log-loss differences below about 0.015 nats are noise at this sample size.
- The yardstick "1% of log-loss" is not calibrated against what a step of quantisation costs on this model; no second build exists here to compare.
- Per-layer LRU with equal quotas was used, not one cache across layers.
- The simulation of time assumes reads that wait and nothing else changing.
- The new section of the note (its section 8) was added after the referee pass and has not been refereed.

---

## 12. Going under the bottleneck: what is fundamental about it

The user asked to go deeper and attack the main bottleneck itself. This section measures what the bottleneck is made of,
proves a floor for schedules that skip experts, and tests on the model what foresight is worth. It was refereed once
(`io-theory/referee2/FINDINGS.md`); the referee's main finding, that my first conclusion did not follow, is dealt with in
12.5 and 12.7. Section 11's numbers are superseded here.

### 12.1 One rule's curve, with error bars

**[measured]** `soft3.py`, 44 texts (source code, manual pages, documentation, four chat exchanges), 21,842 tokens read with their true tokens, every pass through the real model, 26 experts kept per layer (a tenth), LRU, the router's bias toward experts in memory. Exact model: 1.301 nats per token. Errors are one standard error over the 44 texts.

| Bias β | Reads per token | Log-loss increase | Divergence from exact (KL) | Same top token | Tokens/s, computed |
|---|---|---|---|---|---|
| 0 (exact) | 108.2 | 0 | 0 | 100% | 20 |
| 0.25 | 59.6 | +0.010 ± 0.004 (0.8%) | 0.087 | 91.4% | 30 |
| 0.5 | 34.0 | +0.027 ± 0.005 (2.1%) | 0.142 | 89.3% | 41 |
| 0.75 | 20.2 | +0.072 ± 0.009 (5.6%) | 0.215 | 86.6% | 50 |
| 1.0 | 12.0 | +0.160 ± 0.016 (12%) | 0.337 | 82.5% | 59 |

- Section 11's table came from 1,898 tokens. Three runs of the same rule on those texts, differing only in how ties are broken, gave +0.005, +0.007 and +0.045 at β = 0.25. Anything under about 20,000 tokens is too small for this.
- The divergence from the exact output is several times the loss of quality: the changed model is a different predictor of nearly the same quality, not a noisy copy.
- Tokens/s is 13 ms plus 0.34 ms per read, not run, and about a tenth optimistic because it leaves out the delay at the start of each read.

### 12.2 What the bottleneck is made of: an expert cannot be replaced

**[measured]** `expfunc.py` (three texts of 256 tokens, every third layer, the 32 most probable experts of each cell):

- The outputs of two of a cell's eight experts have cosine 0.022 on average beyond the first layer, 0.16 in the first.
- Regressed on the 24 experts ranked just below the chosen eight, a chosen expert's output is explained to 1.2 to 3.7%. Regressed on all 31 others, the other seven chosen ones included, 1.6 to 7.4%. Random directions would explain 1.2 to 1.5%.
- The first layer is different: 7 to 37% against all others. Its experts are noticeably alike.
- Giving the 8th expert's weight to the 9th changes the layer's routed output by 0.204 of its norm; omitting the 8th, by 0.145. The ratio 1.41 is that of orthogonal vectors.

**[proved]** If a share ρ² of an expert's output lies in the span of the other experts' outputs, then whatever combination of them is produced in its place, the routed output is wrong by at least √(1 − ρ²) times that expert's weighted output.

So beyond the first layer an expert that is not read is absent from the routed output, and nothing in memory repairs it. The saving does not come from experts resembling each other. It comes from the network losing little when a sizeable part of every routed output is wrong.

### 12.3 Where the divergence sits: the model's own doubt

**[measured]** on the 21,842 tokens:

- At the 39% of positions where the exact model gives its top token at least 0.99, the divergence is 0.003 to 0.058 across the four biases, 1 to 7% of the total.
- The changed model's own confidence shows the same split: where its top probability is at least 0.99 (34 to 39% of positions) sits 2 to 5% of the divergence; at least 0.9 (52 to 56%), 13 to 17%.
- It is a usable sign, not a proof: at β = 1, one in a hundred of the positions where the exact model is that sure has a divergence above one nat.

This is the counterpart for free text of the Space Barrier paper's forced tokens. A rule that re-reads where the pass is unsure was not run; the unsure positions are half to two thirds of all, so I expect little from it.

### 12.4 A floor for schedules that skip experts

A skipping schedule applies a subset of the exact model's 8 experts with their weights unchanged. Each skipped use has a penalty; with the penalty w² / Σw² of the cell's weights, the total is the *energy* skipped (the relative squared change of the routed outputs if outputs were orthogonal of equal norm; they are orthogonal but not of equal norm, so it is a measure, not the measured change).

**[proved]** (note, Theorem 22) For a fixed routing, every skipping schedule with room for C experts and all prices ν, μ ≥ 0:

reads + μ·energy ≥ Σ over experts of a two-state shortest path − ν·C·(cells − 1),

where the path chooses, use by use, between holding the expert (ν per cell), fetching it (1) and skipping the use (μ times its penalty). The referee brute-forced 343,822 small cases: the bound never exceeded the optimum and equalled it in about half.

**[computed on the trace of section 5, exact routing]** `softfloor_fine.py`, `ski.py`:

| Mean energy skipped per cell | 0 | 0.02 | 0.05 | 0.10 | 0.15 |
|---|---|---|---|---|---|
| Floor, reads per token | 53.6 | 36.1 | 23.4 | 10.9 | 4.6 |
| Skip an absent expert whose weight is below a threshold, LRU | 107.9 | 88 | 68 | 45 | 28 |

- At equal energy the threshold rule is 2.4 to 6 times above the floor. In combined cost (reads plus μ times energy) the best rule without foresight is 1.6 to 2.0 times the floor for μ from 1 to 20.
- Ski rental (read an expert once the energy of its skipped uses reaches a constant) is no better than the threshold: 63.6 against 56.1 at μ = 5, or 55.0 if the count is forgotten after four tokens. The floor is 30.8.
- The floor is for the exact routing. On the model the routing changes with what is skipped.

### 12.5 A schedule with foresight, run on the model

The referee's main point was that the floor does not exclude far fewer reads; what the rules lack is foresight. So I tested foresight directly.

**[measured]** `plan_eval.py`: the minimising paths of the theorem, computed from the exact routing of each whole text, with room for 26 experts per layer enforced, then imposed on the real model (the model's current experts that are in the planned memory are applied, the others skipped). 21 texts, 10,541 tokens, errors over texts. The floor is computed for the same texts (`floor_plan.py`).

| Schedule | Reads per token | Energy skipped, planned / in the run | Floor at the planned energy | Log-loss increase | KL |
|---|---|---|---|---|---|
| Planned with foresight, μ = 8 | 31.9 | 0.051 / 0.066 | 21.4 | +0.010 ± 0.006 | 0.089 |
| Planned with foresight, μ = 5 | 19.3 | 0.098 / 0.112 | 10.7 | +0.035 ± 0.007 | 0.149 |
| Planned with foresight, μ = 3 | 12.5 | 0.135 / 0.152 | 6.3 | +0.057 ± 0.013 | 0.222 |
| Skip below weight 0.11, no foresight | 40.5 | 0.099 | | +0.028 ± 0.008 | 0.143 |
| Skip below weight 0.12 | 28.2 | 0.137 | | +0.054 ± 0.010 | 0.191 |
| Skip below weight 0.14 | 15.4 | 0.199 | | +0.114 ± 0.014 | 0.286 |
| Replace, β = 0.5 | 32.7 | | | +0.029 ± 0.009 | 0.164 |
| Replace, β = 1.0 | 11.7 | | | +0.179 ± 0.030 | 0.383 |

Three readings:

1. **Foresight is worth about a factor of two in reads at equal loss.** Near a loss of 0.03: 19 reads against 33 to 41. Near 0.055: 12.5 against 28. At 0.010: 32 against the 60 of 12.1.
2. **The floor is nearly attained.** In combined cost the plans are 1.3 times the floor for the same texts.
3. **For skipping schedules the loss follows the energy skipped in the run**, with or without foresight: energies 0.066, 0.099, 0.112, 0.137, 0.152, 0.199 go with losses 0.010, 0.028, 0.035, 0.054, 0.057, 0.114. Replacing schedules do not lie on this relation.

### 12.6 What did not lower the curve of the rules without foresight

Run on the model, about 1,900 tokens each: a bias that grows with depth; a bias in probability instead of log-probability; a larger bias after tokens the exact model expected; using what is in memory now and reading the true experts for later; skipping in place of replacing (the curves cross and do not differ in log-loss at that size; renormalised skipping is clearly worse). Not run on the model: ski rental, and re-reading on doubt.

### 12.7 The target, and what is known about it

The target of 11.3 was 10 reads per token at 0.01 nats, with a tenth of the experts in memory. On technical text read with its true tokens:

| | Loss 0.010 | Loss about 0.03 | Loss about 0.055 |
|---|---|---|---|
| Rules without foresight **[measured]** | 60 reads | 33 to 41 | 28 |
| A skipping schedule with foresight **[measured]** | 32 | 19 | 12.5 |
| Floor for skipping schedules, through reading 3 of 12.5 | 17 | about 10 | about 5 |

- **I withdraw last turn's conclusion** that the target "looks out of reach". It did not follow from what I had, and the referee was right to say so.
- What can be said: for skipping schedules, 10 reads per token needs at least 0.10 of the energy skipped (**[proved]** for the exact routing), and that energy goes with a loss near 0.03 (**[measured]**, not proved). So for skipping schedules the target as stated is excluded on those two conditions, and a weaker one is not: **10 reads per token at 0.03 nats, a fortieth of the log-loss.** A schedule with foresight is within a factor of two of it; the rules without foresight within a factor of four.
- No floor is known for replacing schedules.

**The problem this leaves is foresight:** knowing, when an expert is absent, whether it is about to be used again and again. It is worth a factor of two on the model. Section 7.3 found the gaps between uses hard to predict from simple features; nothing better was tried here.

A soft schedule is also noise in the model's own pointers: at β = 0.25 the rule replaces 16% of the model's choices of experts, at β = 1.0, 41%. The Sequential NOR work builds computations that stay correct with up to 44.68% of their pointers resampled. A model built or trained to tolerate more pointer noise would move every curve above; that is a statement about how to build a model, not about how to run this one.

### 12.8 Not checked

- All quality figures are on text read with its true tokens. Generated text was not tested, and nothing was run end to end from the SSD.
- The texts are technical English, code and a few chat exchanges, one of them Russian.
- The schedule with foresight uses the exact routing of the whole text, which no generator has. It shows what foresight is worth, not how to get it.
- The floor is for the exact routing and one shared room; on the model the routing changes and the room is per layer.
- The relation between energy and loss is six points on 10,541 tokens.
- The orthogonality measurement is on 768 tokens and 14 of 40 layers.
- The foresight experiment and the per-text error bars were added after the second referee pass and are not refereed.
- You approved installing scipy; I did not install it. Nothing here needed it.

---

## 13. Looking for a way around the chain

The user asked for a hack or a complexity-theoretic breakthrough instead of more tuning. The chain of section 12 has four
links, so any way around must cut one. This section tests the one cut not yet tried, then states the wall in the terms
of complexity theory.

### 13.1 The untried cut: an expert's own small shadow

An expert cannot be replaced by other experts (12.2). But the router sends an expert only inputs from a narrow region,
and on a narrow region a large nonlinear map may be nearly affine and of low rank. If so, a few kilobytes per expert in
memory, its *shadow*, could stand in for it when it is absent, and by 12.5 the loss would fall with the energy the
shadow explains.

**[measured]** `shadow.py`: the real model, 21 texts, 15,309 tokens. Shadows were fitted on 11 texts and judged on the other 10 (about 240 uses per expert to fit). The table gives the share of an expert's output that each shadow explains on the held-out texts.

| Layer | Cosine of an input to the expert's mean input | The expert's mean output | Affine map of the input, rank 16 | Affine map, full | Any rank-64 output basis, best coefficients |
|---|---|---|---|---|---|
| 0 | 0.73 | 16% | 47% | 57% | 71% |
| 5 | 0.54 | 5% | 14% | 13% | 47% |
| 10 | 0.51 | 3% | 7% | below 0 | 39% |
| 20 | 0.40 | 1% | 0% | below 0 | 34% |
| 30 | 0.40 | 0% | 0% | below 0 | 29% |
| 35 | 0.49 | 2% | 7% | below 0 | 40% |
| 39 | 0.57 | 10% | 38% | 39% | 65% |

- **In the first and last layers the idea holds.** An affine map fitted on other texts explains 57% and 39% of an expert's output.
- **In the 38 layers between it fails.** A fixed output explains 0 to 5%, a low-rank affine map 0 to 14%. Even a rank-64 output basis with the best possible coefficients explains under half, so an expert's outputs are not confined to a small subspace. ("Below 0" means the fit, made from about 240 examples in 2,048 dimensions, is worse than predicting nothing.)
- More fitting data might improve the affine maps somewhat. The mean and the low-rank figures do not suggest much.

So the experts of the middle layers are high-rank nonlinear maps on their own inputs. This is the sixth kind of structure looked for and not found there: sparse hidden units (7.1), low-rank inputs (7.1), compressible codes (7.1), resemblance between experts (12.2), a small output subspace, and an affine shadow.

### 13.2 The wall, stated in complexity theory

Consider one expert application: the weights W (1.44 MB) are on one side, the input x (2,048 numbers) on the other, and the output y = f_W(x) (2,048 numbers) is wanted.

- **If the side holding W can compute**, x goes one way and y comes back: about 8 KB cross the channel. That is the communication complexity of the task, up to constants.
- **If the side holding W can only be read**, the question is how many stored cells must be read. That is the cell-probe complexity of matrix-vector multiplication with preprocessing. For a store that keeps the weights themselves, every entry is needed (**[proved]**, 9.3). For a store that may keep anything computed from the weights, nothing better than a logarithmic saving is known for small alphabets, and a saving by a factor d by table lookup costs space exponential in d.

The whole bottleneck is the ratio of these two: 1.44 MB against 8 KB, a factor of about 180. An SSD is a store that can only be read. Every measurement in 7.1, 12.2 and 13.1 is an attempt to find structure that would let a read-only store answer with fewer cells, and all came back empty for the middle layers.

A breakthrough in the strict sense would be a data structure that applies a quantised matrix to a vector, approximately, on the inputs the model produces, reading a vanishing fraction of the matrix. Theory does not forbid it: the known lower bounds for small alphabets are near the size of the output, and for Boolean matrices such a structure exists. But I found no property of these experts for it to use.

### 13.3 The four links and what cuts each

| Link | What would cut it | Status |
|---|---|---|
| Generation fixes the order | Tokens known before they are computed | Prompts, forced and copied text: 2.5 to 43 times fewer reads (8.1). Guessing free text pays only at about 97% accuracy; the model's draft head has 80 to 90%. |
| The order fixes which experts are asked for | Letting the choice depend on memory | 3.2 times fewer reads for 2% of log-loss (12.1). |
| The gaps fix the re-reads | Foresight about which absent expert is about to be used | Worth a factor of two on the model (12.5). No source of it yet. |
| Each re-read is a whole expert | A store that computes, or structure in the expert | Structure: not found (13.1, 13.2). A store that computes: not an SSD. |

### 13.4 Where a breakthrough can still be

All three change the object, not the algorithm.

1. **Parameters that are looked up, not multiplied.** A lookup reads a vector, so it sits on the cheap side of 13.2. Qwen4 already keeps 20 of its 57 billion parameters this way, at 2 KB per token. The first and last layers' experts are the nearest thing inside the model as it is (13.1); replacing their absent experts by shadows would touch 2 of 40 layers.
2. **Decoding that is shallow.** A model that produces many tokens per pass makes its own tokens "known" within the pass, and the cost per token becomes that of reading a prompt. A sibling session measured, on the diffusion model ZAYA1.5-8B on this Mac, that a pass's 16 canvas rows read 5.1 experts a layer where 16 separate tokens would read up to 16. Not measured here, and that model fits in memory anyway.
3. **Foresight by running ahead.** While the SSD is busy the GPU is idle. It could run the model ahead with absent experts skipped, to see which experts the next tokens will ask for, and fetch those. Processors do this under the name run-ahead execution. It would supply the missing foresight of 12.5. It can only be tested with real generation, which was not done.

For this model as it is, with one SSD, the menu is the measured one: about 3 times fewer reads than exact generation for 2% of log-loss, and about 5.6 times if foresight can be had.

### 13.5 Not checked

- Shadows were fitted on about 240 uses per expert; a large calibration set was not tried.
- The run-ahead idea is untested. (Tested afterwards: section 14.)
- Whether a second SSD adds its bandwidth was not measured (one device does not gain from parallel reads, 2.1).
- The communication and cell-probe statements are standard, cited from sections 9.3 and 9.7; nothing new is proved here.

---

## 14. The run-ahead test

Added 2026-12-12. The user asked for the run-ahead idea of 13.4 to be tested with real generation: while the SSD is busy, run the model ahead with absent experts skipped, and use what it asks for as the foresight that section 12 found missing.

**Result. The run-ahead predicts well, and real timing takes most of it away.** If it cost no time it would give 77% of what a perfect 8-token prediction gives: 36% fewer reads at equal loss on generated text. But a run-ahead token costs a full token of computation, so it gets ahead only while the real run waits for the SSD longer than it computes, and it loses its lead at every wrong guess (21% of tokens). Under that timing it gives 24 to 30% of the gain: 10 to 14% fewer reads at equal loss at 49 to 66 reads a token, and nothing at 25. In speed that is about 1.1 times where it fits. It is not the route to 10 or 20 reads a token.

On the way: generation token by token with the experts on the SSD works and reproduces the simulations (14.2), and the exact model turned out to be defined only up to rounding (14.3).

### 14.1 How far ahead foresight has to see

**[simulated]** on recorded routing. The rule: an absent expert is read or skipped by the first move of the two-state shortest path of 12 run on the *predicted* requests of the next w tokens; eviction is by furthest predicted use (`ra_policy.py`). On the recorded exact routing of the 21 texts (10,541 tokens), with a perfect prediction, as a share of the gain that unlimited foresight gives (combined cost at 8 reads per unit of energy: 74.1 with no prediction, 46.7 with all of it):

| Tokens of lookahead | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| Share of the gain | 37% | 48% | 62% | 81% | 97% | 100% |

Offering the last 8 or 32 tokens' requests as if they were the next ones gives 11%. So the gain is foresight, not history, and 8 to 16 tokens of it are enough.

### 14.2 Token-by-token generation with the experts on the SSD

**[measured]** `ra_gen.py` runs the model one token at a time with 2.3 GB of dense weights in memory and room for 26 experts a layer per row; an expert the rule decides to read is read from the model's files (9 byte ranges) straight into its slot of a GPU array. A slot computes exactly what the model's own layer computes (difference 0).

| Rule (no foresight), 10,541 tokens | Reads per token | Energy skipped | Log-loss increase | KL |
|---|---|---|---|---|
| Everything read (exact) | 104.8 | 0 | 0 | 0 |
| Read if energy share above 1/16 | 66.3 | 0.043 | +0.022 ± 0.009 | 0.096 |
| above 1/12 | 46.3 | 0.085 | +0.038 ± 0.010 | 0.139 |
| above 1/8 | 20.9 | 0.169 | +0.099 ± 0.013 | 0.244 |

The simulation on recorded routing predicted 46.0 reads at energy 0.085 and 20.7 at 0.167 for the last two rows: within 1%. Reading ran at 2.42 GB/s and 0.60 ms an expert (an expert here is 9 separate ranges; 2.0 TB were read in the pass).

### 14.3 The exact model is only defined up to rounding

**[measured]** The same exact model on the same text, run whole, in chunks of 64, 8 or 1 tokens, and token by token in a batch of 4, gives outputs that differ pairwise by KL 0.010 to 0.026 (one text), and 0.039 between token-by-token and a layer at a time over the 21 texts, with log-loss differing by −0.005 nats (no direction). The two runs choose the same experts in 93% of cases. The build computes in 16-bit floats, and near-ties among experts fall either way. Two consequences: a KL under about 0.04 is not a loss, and log-loss differences under about 0.01 nats are inside the arithmetic. Every comparison in this section is against the token-by-token exact run of the same batch shape, which is reproducible (two exact rows agree exactly; a second run gives the same reads).

### 14.4 What a run-ahead predicts

Built (`ra_gen.py`): after each token a row's state is forked and run ahead on its own greedy guesses, with every absent expert skipped and nothing read. The routers' choices in that run are the prediction given to the rule of 14.1. Two text sets: the real texts of section 12 (the run-ahead never sees the continuation), and 16 answers generated by the exact model itself (4,096 generated tokens, `ra_prompts.json`), replayed token by token.

**[measured]** Share of a token's actual requests, weighted by energy, that the run-ahead had predicted, and how often its guessed token was the actual one:

| Tokens ahead | 1 | 2 | 3 | 4 | 6 | 8 |
|---|---|---|---|---|---|---|
| Real text (3 texts, 1,536 tokens): requests predicted | 78% | 70% | 64% | 58% | 51% | 46% |
| Real text: guessed token right | 70% | 57% | 46% | 40% | 30% | 24% |
| Generated text (16 answers): requests predicted | 85% | 80% | 75% | 71% | 65% | 59% |
| Generated text: guessed token right | 87% | 77% | 69% | 62% | 51% | 42% |
| The requests of that many tokens ago, offered as the prediction | 51 to 54% | 41 to 45% | 37 to 42% | 35 to 40% | 34 to 38% | 34 to 37% |

The run-ahead's first token is the real token itself with absent experts skipped. That pass names 88 to 91% of the token's own requests before the real pass reaches them.

### 14.5 Reads at equal loss, when the run-ahead costs no time

Idealised: a fresh run-ahead after every token, finished instantly. Cost is the quantity the rule minimises, reads plus μ times the energy skipped per token; the share is of the difference between no prediction and a perfect prediction of the next 8 tokens.

**[measured]** Real text, 3 texts:

| μ | No prediction | Run-ahead | Run-ahead two tokens old | Perfect prediction | Share of the gain |
|---|---|---|---|---|---|
| 8 | 84.5 | 70.1 | 74.4 | 61.2 | 62% (43% two tokens old) |
| 12 | 99.3 | 83.2 | | 71.7 | 58% |

**[measured]** Generated text, 16 answers. Loss is the KL from the exact model; on generated text the log-loss of the exact model's own chosen token is about equal to it and biased upward, so KL is the measure here.

| Rule | Reads per token | Energy skipped | KL |
|---|---|---|---|
| Everything read (exact) | 102.2 | 0 | 0 |
| No prediction, μ = 8 | 19.8 | 0.173 | 0.210 ± 0.038 |
| No prediction, μ = 12 | 46.5 | 0.084 | 0.114 ± 0.023 |
| No prediction, μ = 16 | 67.2 | 0.040 | 0.077 ± 0.015 |
| Perfect prediction, μ = 5 | 16.5 | 0.127 | 0.159 ± 0.029 |
| Perfect prediction, μ = 8 | 28.4 | 0.077 | 0.096 ± 0.020 |
| Perfect prediction, μ = 12 | 43.3 | 0.038 | 0.063 ± 0.013 |
| Perfect prediction, μ = 16 | 54.2 | 0.019 | 0.051 ± 0.010 |
| Run-ahead costing no time, μ = 8 | 32.6 | 0.080 | 0.105 ± 0.021 |

At equal KL (interpolated along the arms without prediction): the perfect prediction needs 16.5 reads where no prediction needs 31.0, and 28.4 where it needs 55.9. That is 47% and 49% fewer. The idealised run-ahead needs 32.6 where no prediction needs 50.9: **36% fewer**, and 77% of the perfect prediction's gain in cost (lower by 17.2 ± 0.4 of 22.4, paired over the answers).

So the prediction is good. The question was never only that.

### 14.6 Real timing takes most of it away

A run-ahead token is one forward pass of the model. It costs what a real token's computation costs. The GPU does one thing at a time, so the run-ahead runs only while the real run waits for the SSD.

**The model.** c is the computation of a token (13 ms in the engine), τ the time to read one expert (0.60 ms measured in this harness; 0.33 ms at the SSD's 4.3 GB/s), R the reads per token. The real token takes c + Rτ. In that time the run-ahead makes ρ = Rτ / c tokens. Its lead grows by ρ − 1 tokens per real token. When its guess of a token is wrong it has run on a wrong text and is restarted from the real state.

**[proved]** in this model: if each guess is right with probability a, the expected lookahead is at most (ρ − 1) · a / (1 − a). After k real tokens without a restart the lead is at most (ρ − 1)k, and the number of real tokens since the last restart has mean a / (1 − a). Two consequences:

- At ρ ≤ 1 there is no lookahead at all. The run-ahead gets ahead only if the real run waits for the SSD longer than it computes: R > c/τ, which is 22 reads a token with this reader and 39 at the SSD's full rate.
- An expected lookahead of L tokens needs R ≥ (c/τ)(1 + L(1 − a)/a). With the measured a = 0.79, L = 4 needs 45 reads a token with this reader and 81 at the SSD's full rate. From 14.1, 4 tokens of perfect lookahead give 62% of the gain.

The faster the storage, the less a run-ahead can give. And the fewer reads the rule achieves, the less time the run-ahead has: it is limited by the very reads it is meant to remove.

**[simulated]** The same on recorded routing (`ra_chase_sim.py`, 10,541 tokens, μ = 8), with a prediction that is *perfect* but only reaches as far as the run-ahead has got. Share of the perfect 8-token prediction's gain:

| Run-ahead tokens per real token (ρ) | Guess right 50% | 70% | 85% | 95% | 100% |
|---|---|---|---|---|---|
| 1 | 0% | 0% | 0% | 0% | 0% |
| 1.25 | 0% | 4% | 19% | 50% | 95% |
| 1.5 | 5% | 18% | 40% | 70% | 97% |
| 2 | 20% | 40% | 62% | 84% | 98% |
| 3 | 39% | 58% | 76% | 91% | 99% |

**[measured]** The run-ahead under this timing, on the 16 generated answers (reads are measured; the timing is imposed by the rule for what the run-ahead has reached, see 14.9). Its guess was right at 79% of tokens.

| μ, ρ | Mean lookahead | Reads | KL | Share of the gain in cost | Reads without prediction at equal KL | Fewer reads |
|---|---|---|---|---|---|---|
| 8, 1.5 | 1.5 tokens | 24.9 | 0.186 | 24% (5.4 ± 0.6) | 24.5 | none |
| 12, 2 | 2.9 | 49.4 | 0.093 | 30% (7.4 ± 0.8) | 57.1 | 13.5% |
| 16, 2.5 | 3.5 | 65.9 | 0.069 | 30% (8.0 ± 1.0) | 72.9 (extrapolated) | 10% |

**[simulated]** Speed at equal KL, from these reads and the model (time per token c + max(Rτ, ρc)):

| | Without prediction | Run-ahead, real timing | Perfect prediction, free |
|---|---|---|---|
| KL 0.093, τ = 0.60 ms | 21.1 tokens/s | 23.4 (1.11×); fits, the wait allows ρ = 2.3 | 32.7 (1.55×) |
| KL 0.069, τ = 0.60 ms | 17.6 | 19.0 (1.08×); fits, the wait allows ρ = 3.0 | 27.0 (1.53×) |
| KL 0.186, τ = 0.60 ms | 36.1 | 30.8 (0.85×); does not fit, the wait allows ρ = 1.15 | 47.9 (1.33×, extrapolated) |
| τ = 0.33 ms, all three | | does not fit: the wait allows ρ = 0.6, 1.25 and 1.7 | 1.2 to 1.4× |

So with this reader the run-ahead is worth about 1.1 times at 50 to 66 reads a token and costs time at 25. With a reader at the SSD's full rate it has no room. A perfect prediction that cost nothing would be worth 1.3 to 1.55 times with this reader and 1.25 to 1.4 at the SSD's full rate: that is the whole prize of foresight at this cache size, because the 13 ms of computation stay.

### 14.7 The one-pass window kind does not work

One pass over a window of guessed tokens, all positions at once, each pass refining the guesses of the one before. **[measured]** on 3 generated answers, μ = 8: cost 76.4 with a pass at every token and 79.5 with a pass every second token, against 79.4 with no prediction, 63.6 for the token-after-token run-ahead and 55.7 for the perfect prediction. Its guess one token ahead is right 24 to 32% of the time (4 to 6% with a pass every second token) against 87%; it predicts 50 to 56% of the next token's requests, where the requests of the token before already give 51%. This is section 8 again: the iteration advances one token a pass, and here the text also advances one token a pass.

### 14.8 What this means for the target

- Foresight was what section 12 found missing. A run-ahead supplies the information (77% of a perfect prediction when free) and cannot supply it in time: it is as slow as the model, and it is paid for in the SSD waits it is meant to remove.
- For this build and this SSD, the route to 10 or 20 reads a token does not go through a run-ahead. Below about 22 reads a token (39 at the SSD's full rate) it gives nothing, by the inequality of 14.6.
- What would change the answer is a predictor of the next tokens' requests that is several times cheaper than the model. The window kind is not one (14.7). A small model trained to predict requests, or the model's own drafting head feeding one batched pass, were not tried. **[conjectured]** The routers sit at 40 depths of the model's own state, so a predictor that does not compute that state has to learn it; nothing measured here says it can.
- A slower store changes the balance the other way. At 1 GB/s an expert takes 1.44 ms and 20 reads a token already allow ρ = 2.2. A run-ahead helps most where reading is slowest, and there the total is slow anyway.

### 14.9 Not checked

- No engine with a run-ahead was built. Speeds come from measured reads and three numbers: 13 ms of computation a token (the engine in memory), 0.60 ms an expert (this harness) and 0.33 ms (1.44 MB at 4.3 GB/s). The model lets the GPU do one thing at a time and makes the real run wait for each read; overlap of reads with computation is not in it.
- The run-ahead under real timing was emulated from run-aheads launched at every token: one that has been right since its restart is the one launched at the restart, and positions past that one's 11 tokens are taken from a later launch, which is slightly fresher than the real thing would be. A decision uses only what the run-ahead had made before the token started.
- Greedy decoding. With sampling a guess is right less often. Not measured.
- The generated answers are the exact model's; the rows that skip experts are fed its tokens. In use a row follows its own tokens and its run-ahead should agree with it a little more often. Not measured.
- The rule's settings (8 tokens of window, holding price 0.03, predictions taken at face value) were set for a perfect prediction and not tuned for an imperfect one. Keeping the old run-ahead's predictions after a restart is implemented (`stale`) and was not run.
- The idealised run-ahead on generated text was run at μ = 8 only; on real text on 3 texts only. The generated set is 16 prompts of 256 tokens.
- Reads at equal KL below 0.077 are extrapolated beyond the arms without prediction (marked).
- The generation pass counts reads from one step later than the replays (0.3%). Replaying the rules without prediction on 3 answers reproduced the generation pass: reads within 0.3%, KL equal to three decimals, the exact row against its saved outputs at KL 0.0001.
- Using the run-ahead's first pass to issue a token's reads ahead of its layers (88 to 91% of them are named one pass early) was not evaluated.

---

## 15. Approaches of another kind: late delivery, and pages smaller than an expert

Added 2026-12-12. The user set predictors of requests aside (a predictor is a drafter under another name, and section 14 measured what that gives) and asked for approaches of a different kind. This section sorts what a token demands of the store, tests the two relaxations that had not been tested and need no prediction, and corrects a verdict of section 7.1 that was judged by the wrong measure.

**Result. One of the two works in part, the other is closed.**

- **Time.** An absent expert can be applied to the input it was asked for and its output added a layer or two *late*, when its bytes arrive, so the read runs behind the computation and the token does not wait. Done for every absent expert this fails: one layer of lateness costs a quarter of the divergence of dropping them. Done only for the low-energy ones, while the token still waits for the important ones, it works. On a simulated timeline of the read channel this mixed rule is 1.3 to 1.5 times faster than the waiting rule at equal loss (a tenth of the experts in memory: 47 tokens/s where waiting gives 31, both at KL 0.14; a fifth: 56 against 41). **With read times measured on this SSD the gain is 1.1 to 1.25 times, and nothing below KL 0.07** (15.8): a lone read takes over two layer steps where the simulation had one. The rule itself was then run in generation from the SSD, with real reads and real late application, and behaves as measured here.
- **Page size.** Per input, a quarter of an expert's rows carries 92 to 97% of its output's energy. Which quarter changes with every input, does not persist and does not cluster, so nothing smaller than an expert can be paged.

### 15.1 Five things a token demands, and what relaxing each costs

| The token demands | The relaxation | What it gives, measured here |
|---|---|---|
| The 8 experts its router picked | Another expert, or none | 3.2 times fewer reads for +0.027 nats (12.1) |
| Each of them whole | Part of an expert | Not possible: 15.4 |
| At that layer | Its output a layer or two late | 1.3 to 1.5 times in speed at equal loss, for the low-energy ones only: 15.2, 15.3 |
| With no notice (the router needs the layer before) | A prediction | A guess one layer early: 9 to 19% (5.5). A run-ahead: 1.1 times (14) |
| Token after token | Tokens known in advance | Prompts: 43 times fewer bytes (7.2). Generated text: nothing (8) |

Every approach so far sits in one row. The third row and the second had not been measured.

### 15.2 How much lateness the model tolerates

`late.py`: the real model a layer at a time on text read with its true tokens (21 texts, 10,541 tokens, the set of 12.5), 26 experts kept per layer, the rule of section 14 without prediction (an absent expert is read if μ times its energy share p exceeds 1, otherwise skipped). An expert delivered late is applied to the mixed streams of the layer that asked for it, and its output enters the streams, with that layer's own weights, at the start of a later layer. The layers between run without it. Errors are one standard error over the 21 texts.

**Lateness is lookahead turned around. [proved]**, up to the last d layers of a token: in the cost model of 5.1, if a fetch asked for at step i may finish any time before step i + d + 1 starts at no loss, then fetching on demand has the elapsed time of prefetching with the bundles known d steps early (5.5: 23 to 72% more tokens/s). Shift every fetch of that schedule d steps later. So a model that tolerated lateness would need no predictor. Whether it does is a property of the model.

**[measured]** Every absent expert read (105 reads a token; they carry 0.27 of the routed energy) and delivered d layers late:

| Delivered | Log-loss increase | KL | Same top token | Share of the loss of never applying them (log-loss / KL) |
|---|---|---|---|---|
| 1 layer late | +0.101 ± 0.024 | 0.268 | 85.5% | 12% / 24% |
| 2 layers | +0.150 ± 0.038 | 0.362 | 82.9% | 18% / 32% |
| 4 layers | +0.260 ± 0.062 | 0.501 | 79.7% | 31% / 44% |
| 8 layers | +0.400 ± 0.081 | 0.657 | 75.7% | 48% / 58% |
| After the last layer | +0.707 ± 0.108 | 0.999 | 68.8% | 85% / 89% |
| Never (in memory for later tokens only) | +0.828 ± 0.113 | 1.127 | 66.6% | |

- **An expert's output is needed by the layers right after it.** Added after the last layer it keeps 11 to 15% of its value: nearly all of an expert's effect goes through later layers.
- **One layer late, for everything, is too much:** KL 0.27 is what the waiting rule has at about 19 reads a token.
- Never waiting at all, with one read channel serving in order, is worse than the mixed rule below: 72.6 tokens/s at KL 0.48 with μ = 8 (mean lateness 3.6 layers), 52.8 at KL 0.54 with μ = 12 (8.8 layers), 27.5 at KL 0.62 with everything read (14 layers, two thirds arriving after the last layer). The mixed rule has KL 0.31 at 68 tokens/s, 0.17 at 53 and 0.07 at 26.

**[measured]** The same split by energy: experts with μ_b · p > 1 are waited for, the others delivered one layer late. All absent experts are read, which is more than the channel carries; this isolates the tolerance.

| Late | Their energy per cell | Log-loss increase | KL | The same experts skipped instead (log-loss, KL) |
|---|---|---|---|---|
| p ≤ 1/12 | 0.073 | +0.001 ± 0.005 | 0.068 | +0.036, 0.143 |
| p ≤ 1/8 | 0.135 | +0.021 ± 0.007 | 0.093 | +0.092, 0.244 |
| p ≤ 1/5 | 0.184 | +0.021 ± 0.007 | 0.132 | +0.224, 0.451 |
| All | 0.268 | +0.101 ± 0.024 | 0.268 | +0.828, 1.127 |

Two layers late at p ≤ 1/8: +0.010 ± 0.008, KL 0.117. **The low-energy experts tolerate a layer or two of lateness**: 30 to 50% of the KL of skipping them, and 3 to 23% of the log-loss.

### 15.3 The mixed rule on one read channel

**The rule.** At a cell, an absent expert with μ_b · p > 1 is waited for. Any other absent expert is read without waiting if the channel can start it within 0.2 ms of the layer's experts starting, and skipped otherwise; this limit keeps the unwaited reads to what the channel carries. An unwaited expert's output is added at the first layer that starts after its read is done; the few still running when the last layer ends are waited for. It is in memory for the following tokens either way.

**The timeline.** Per token: a layer step of 0.325 ms with the router firing halfway; one channel; a read takes 0.34 ms (one record at 4.3 GB/s) plus 0.15 ms when it starts on an idle channel (5.1's constants); waited reads go first; a read already running is not interrupted. The waiting rule is timed the same way. Check, on two texts: the mixed code with nothing left unwaited reproduces the waiting rule's reads, loss and time exactly.

**[loss measured, time simulated]** A tenth of the experts in memory:

| Rule | Reads a token (waited + unwaited) | Energy skipped / late | Log-loss increase | KL | Same top | ms a token | Tokens/s |
|---|---|---|---|---|---|---|---|
| Waiting, everything read (exact) | 104.6 | 0 | 0 | 0 | 100% | 53.7 | 18.6 |
| Waiting, μ = 16 | 66.2 | 0.043 | +0.020 ± 0.007 | 0.097 | 91.6% | 39.4 | 25.4 |
| Waiting, μ = 12 | 46.3 | 0.085 | +0.036 ± 0.008 | 0.143 | 89.7% | 32.0 | 31.3 |
| Waiting, μ = 8 | 20.9 | 0.169 | +0.092 ± 0.013 | 0.244 | 86.5% | 22.2 | 45.0 |
| Waiting, μ = 5 | 8.4 | 0.271 | +0.224 ± 0.030 | 0.451 | 80.9% | 17.0 | 58.9 |
| Mixed, μ_b = 16 | 66.0 + 19.9 | 0.017 / 0.022 | +0.004 ± 0.005 | 0.071 | 92.8% | 38.3 | 26.1 |
| Mixed, μ_b = 12 | 46.3 + 28.3 | 0.035 / 0.041 | +0.013 ± 0.005 | 0.094 | 91.6% | 30.6 | 32.7 |
| Mixed, μ_b = 8 | 21.5 + 33.7 | 0.079 / 0.064 | +0.037 ± 0.009 | 0.142 | 89.7% | 21.4 | 46.8 |
| Mixed, μ_b = 6.5 | 14.7 + 33.9 | 0.098 / 0.071 | +0.045 ± 0.013 | 0.170 | 88.3% | 18.9 | 52.8 |
| Mixed, μ_b = 5 | 9.1 + 33.7 | 0.118 / 0.081 | +0.055 ± 0.015 | 0.211 | 86.7% | 16.9 | 59.2 |
| Mixed, μ_b = 3 | 3.2 + 32.5 | 0.148 / 0.096 | +0.125 ± 0.025 | 0.309 | 84.2% | 14.7 | 68.2 |

The unwaited outputs arrive 1.1 to 1.5 layers late on average; 3 to 4% of them after the last layer. In memory the model runs at 77 tokens/s.

**At equal loss** (the waiting rule interpolated between its rows):

| Loss | Waiting | Mixed | Gain |
|---|---|---|---|
| KL 0.094 | 25.1 tokens/s | 32.7 | 1.30 |
| KL 0.142 | 31.2 | 46.8 | 1.50 |
| KL 0.170 | 34.0 | 52.8 | 1.55 |
| KL 0.211 | 39.4 | 59.2 | 1.50 |
| KL 0.309 | 48.6 | 68.2 | 1.40 |
| Log-loss +0.013 | 22.5 | 32.7 | 1.45 |
| Log-loss +0.037 | 31.3 | 46.8 | 1.50 |
| Log-loss +0.055 | 34.9 | 59.2 | 1.70 |

**Where the gain comes from. [measured]** The same rule with the unwaited outputs *not* added (those reads only fill memory for later tokens):

| | Waiting only | Unwaited reads fill memory | And their outputs are added late |
|---|---|---|---|
| μ_b = 8, about 46 tokens/s | KL 0.244, +0.092 | 0.194, +0.056 | 0.142, +0.037 |
| μ_b = 5, about 59 tokens/s | KL 0.451, +0.224 | 0.323, +0.135 | 0.211, +0.055 |

About half is memory being filled behind the computation at no cost in time, half is the late outputs. Section 11.2 had found "use what is in memory, read for later" not viable; that was with nothing waited for. With the important experts waited for, it is half of a gain.

**A fifth of the experts in memory. [loss measured, time simulated]**

| Rule | Log-loss increase | KL | Tokens/s |
|---|---|---|---|
| Waiting, exact | 0 | 0 | 26.3 |
| Waiting, μ = 16 / 12 / 8 | +0.009 / +0.015 / +0.060 | 0.076 / 0.108 / 0.194 | 34.9 / 41.6 / 54.8 |
| Mixed, μ_b = 16 / 12 / 8 / 5 | −0.002 / +0.007 / +0.021 / +0.036 (± 0.005 to 0.010) | 0.058 / 0.072 / 0.104 / 0.152 | 35.5 / 42.7 / 56.0 / 65.4 |

At equal KL: 1.24 times at 0.072, 1.36 at 0.104, 1.37 at 0.152. So a model five times its expert memory runs at 56 tokens/s, 73% of the in-memory speed, for +0.021 nats.

**The model's own answers. [loss measured, time simulated]** The 16 generated answers of section 14 read back with their tokens, counted from the first generated token (4,072 tokens). On generated text KL is the measure (14.5). The waiting rule's rows reproduce section 14's token-by-token run from the SSD: 19.8 reads at KL 0.214 here against 19.8 at 0.210 there, 46.6 at 0.111 against 46.5 at 0.114, 67.2 at 0.082 against 67.2 at 0.077.

| Rule | KL | Same top token | Tokens/s |
|---|---|---|---|
| Waiting, exact | 0 | 100% | 18.9 |
| Waiting, μ = 16 / 12 / 8 / 5 | 0.082 / 0.111 / 0.214 / 0.443 | 92.9 / 92.2 / 89.4 / 83.2% | 25.1 / 31.1 / 45.8 / 60.0 |
| Mixed, μ_b = 16 / 12 / 8 / 5 | 0.060 / 0.075 / 0.119 / 0.172 | 94.6 / 93.4 / 91.8 / 90.1% | 25.7 / 32.5 / 47.4 / 60.3 |

At equal KL: 1.12 times at 0.060, 1.33 at 0.075, 1.49 at 0.119, 1.57 at 0.172. The same as on ordinary text.

**A slower reader. [loss measured, time simulated]** At the 0.60 ms an expert that the harness of section 14 measured, the gain is 1.1 to 1.25 times (mixed: 47.0 tokens/s at KL 0.256, 32.6 at 0.161, 21.6 at 0.101; waiting at those losses: 39.9, 26.3, 19.4). The computation of a token leaves the channel 13 ms: room for 38 unwaited reads at 0.34 ms and 21 at 0.60, each a layer later.

**Other limits tried [measured]** at μ_b = 8: starting unwaited reads only within 0.1 ms gives the same point (46.9 tokens/s, KL 0.144); within 0.35 ms, more reads and a slower token (42.4, KL 0.137); no limit with a threshold instead, slower still (36.3, KL 0.134).

**Against the replacing rule** of 12.1 the gain in log-loss is smaller. Its β = 0.5 has +0.029 and KL 0.164 at 32.7 reads (12.5), which is 34 to 41 tokens/s in this timeline; the mixed rule has +0.029 to +0.037 at 42 to 47, with KL 0.14. The two were not combined.

### 15.4 Pages smaller than an expert

**A correction to 7.1.** It reported what is lost by keeping only the largest rows of an expert's hidden layer as amplitudes (9.7%, 23%, 39%), and I called the hidden layer dense. Section 12.5 later found that the loss follows energy. Squared (squares of mean amplitudes, so approximate), the same table reads: half the rows lose about 1% of the block's energy where half the experts lose about 11%; a quarter of the rows about 5% where a quarter of the experts lose about 24%. Per byte, the rows an input needs are far denser than its experts. If they could be fetched, each read would be a quarter of the size and memory would hold four times as much.

**[measured]** `units.py`: the exact model, 19,917 tokens of the 21 texts (1,024 tokens each where the text has them), 7 layers. A row is one row of the gate and up projections and one column of the down projection, 2.7 KB. Sets of rows were fitted on 11 texts and judged on the other 10 (96 to 99% of the held-out uses). Share of an expert's output energy lost when a quarter of its rows (128 of 512) is kept:

| Layer | The 128 largest for this input (needs the whole expert) | The same 128 for every input | The 128 largest at its previous use | Largest over its last 4 uses | 32 pages by co-activation, the best pages for this input (rows read) | 32 random pages, the best for this input |
|---|---|---|---|---|---|---|
| 2 | 6.6% | 49% | 54% | 46% | 47% (98) | 37% |
| 8 | 7.2% | 59% | 51% | 43% | 49% (94) | 35% |
| 14 | 5.3% | 54% | 67% | 52% | 37% (96) | 30% |
| 20 | 8.0% | 66% | 40% | 33% | 61% (84) | 38% |
| 26 | 5.3% | 56% | 46% | 41% | 45% (99) | 41% |
| 32 | 5.7% | 54% | 38% | 32% | 55% (75) | 32% |
| 37 | 3.3% | 21% | 19% | 16% | 24% (76) | 15% |

With a tenth of the rows the first column is 8 to 22%, with half, about 1%. Rows dropped at random would lose 75%.

- **Which quarter matters changes with every input.** A fixed quarter loses half the energy. The quarter that mattered at the expert's previous use is no better, and the last four uses hardly are.
- **The rows do not cluster.** Pages of rows that fire together on other texts, with the best pages chosen knowing the answer, do no better than random pages chosen the same way.
- Layer 37 is different, as the last layers were in 13.1: a fixed quarter loses 21%.
- **The SSD would not serve single rows anyway.** A read under 31 KB is limited by the read count (140,000 a second, 2.1). A quarter of an expert's rows fetched one by one is 128 reads, 0.9 ms, against 0.34 ms for the whole expert in one read.

So the sparsity is real, belongs to the input and has no address. Using it would take knowing the rows before the projections that determine them are read, and rows stored together that are needed together. Neither holds. Closed, this time for the right reason.

### 15.5 A coarse copy of every expert in memory

Section 5.7 left this unmeasured: keep every expert in memory at low precision, so that a miss lowers precision instead of stalling. The build's sizes settle it **[measured sizes]**: the weights are already 3 bits each, and the scale and bias tensors are 14% of an expert. A 2-bit copy is 71% of an expert's bytes and a 1-bit copy 43%. With that much memory plain LRU misses about 1.4% and 5% of requests (5.2), 5 and 16 reads a token, and there is little left to save. How good such copies are was not measured.

### 15.6 What this adds up to

**The ladder, a tenth of the experts in memory, reader at the SSD's full rate [loss measured, time simulated]:**

| | Tokens/s | Log-loss increase |
|---|---|---|
| Exact, waiting | 18.6 | 0 |
| Waiting rule | 25 to 45 | +0.020 to +0.092 |
| Mixed rule | 33 to 59 | +0.013 to +0.055 |
| Everything in memory | 77 | 0 |

*(With read times measured on this SSD the whole ladder is lower and the mixed rule's step smaller: exact 13.8, waiting 19 to 38, mixed 22 to 34 at the same losses. See 15.8.)*

- The mixed rule adds a factor without any prediction: 1.3 to 1.5 on the simulated timeline, 1.1 to 1.25 with read times measured on this SSD (15.8). On the simulated timeline that is the size a perfect and free prediction was worth in section 14 (1.25 to 1.55 times). The two act on different things (one on which experts are read, the other on when), but they were not combined.
- What it asks of an engine: reads issued without waiting, the layer's input and weights kept until the bytes arrive (10 KB), and an expert applied outside its layer's step. None of this was built.
- **The problem it leaves** replaces 5.4's noisy lookahead by measured lateness. One channel with fetch time φ, layer step τ, k requests a step with energy shares p. For each absent request choose: *wait* (the step stalls for the fetch), *late* (the fetch runs behind the computation and its output arrives d steps on, at a loss g_d(p)), or *skip* (loss h(p)); evict as before. Minimise elapsed time under a loss budget. Measured: skipping the low-energy requests costs about 1.3 KL per unit of energy on top of a small floor, and the high-energy ones several times more (never applying any absent expert: 0.27 of the energy, KL 1.13); one layer of lateness costs 30 to 50% of skipping for p ≤ 1/8 and a quarter overall. For a fixed set of fetches of equal length, assigning them to channel slots with a cost per fetch and slot is an assignment problem (**[published, unverified]**: scheduling equal-length jobs with arbitrary cost functions, recalled). The coupling with eviction is what is new.
- **What remains of another kind changes the model or the machine.** Every row of 15.1 is a tolerance a model could be trained for, and each now has a measured starting point: missing experts (12.1), lateness (15.2: nearly free for low-energy experts, a quarter of the loss overall), a router that holds its experts (11.2), and parts of experts that have an address (15.4 shows a factor of four in bytes is there if the rows could be routed). On the machine side the wall of 13.2 stands: a second device that computes would exchange 8 KB per expert where the SSD must deliver 1.44 MB.

### 15.7 Not checked

- **Time is the timeline's, not an engine's** *(15.8 replaces the constants by measured reads, and the gain falls to 1.1 to 1.25 times)*. It rests on three constants (0.325 ms a layer, 0.34 ms an expert, 0.15 ms to start an idle channel), one channel, and the router firing halfway through its layer. The 0.34 ms needs each expert stored as one record; as the build stores them, in 9 ranges, a read took 0.70 ms (2.4). Applying an expert outside its layer's step costs GPU work that the model treats as part of the 13 ms; the engine's kernels run a token's step as one piece, and what splitting it costs was not measured.
- **Text read back with its tokens**: 10,541 tokens of 21 technical texts, and the 16 generated answers. Generation that follows its own tokens under the mixed rule was run afterwards (15.8).
- The admission limit and the thresholds were tried at the values shown, not tuned. The replacing rule and foresight were not combined with the mixed rule.
- At a twentieth of the experts in memory, and with experts of other sizes, nothing was run.
- The pages of 15.4 came from a plain k-means on about 10,600 tokens. A better clustering might find more; the random pages show the scale it would have to beat. Predicting an input's rows from a sketch of the projections kept in memory was not tried; the read-count limit makes it moot on this SSD.
- One pass was stopped by my own memory guard at 13% free memory, with swap 0.6 GB higher: the script kept the exact model's log-probabilities for all 21 texts (6.4 GB). Fixed; the passes reported here ran at 53% free or more.
- This round read about 0.15 TB from the SSD (ten full passes over the 14.8 GB of experts and two partial ones), reads only.

### 15.8 The mixed rule in generation from the SSD, with real read times

Added 2026-12-13 at the user's request. `ra_late.py` is section 14's token-by-token harness with the mixed rule built in. Experts are read from the model's files into slots by native threads (`rdlib.c`). An unwaited read runs in a background thread while the GPU computes the following layers; when it is done the expert is applied, from its slot, to the input its layer saved, and the output is added at a later layer. Each row keeps a timeline with the engine's layer step of 0.325 ms; the harness itself computes a token in about 150 ms, so the speeds below are still the timeline's.

**Result. The rule works end to end, and real read times cut its gain to 1.1 to 1.25 times.** The 1.3 to 1.5 of 15.3 came from a timeline that was too kind to it in two ways.

**The mechanism is right. [measured]**

- The exact row reproduces the saved exact outputs (KL 0.0000 on 140 tokens), and the mixed code with nothing left unwaited equals the waiting rule exactly.
- With 15.3's timing constants, on 8 of the 16 generated answers (2,056 generated tokens), token by token with real reads and real late application against 15.3's layer-at-a-time figures for the same answers:

| Rule | KL, token by token from the SSD | KL, a layer at a time | Tokens/s |
|---|---|---|---|
| Mixed, μ_b = 5 | 0.180 | 0.163 | 60.8 |
| Mixed, μ_b = 8 | 0.123 | 0.115 | 48.2 |
| Waiting, μ = 8 | 0.210 | 0.204 | 46.4 |
| Waiting, μ = 12 | 0.120 | 0.108 | 31.6 |

The two harnesses differ by rounding (14.3). On those constants the gain is again 1.5 times at KL 0.12.

**What a read really takes. [measured]** `overlap.c`, read-only on the model's files, 200 trials each with 2 ms between trials, means. "One record" is a stand-in of the same size in the n-gram file, since the build has no such layout.

| | As the build stores an expert (9 ranges) | As one record |
|---|---|---|
| One expert alone | 0.85 ms | 0.70 ms |
| A cell's 2 / 3 experts together | 1.35 / 1.84 ms | 1.05 / 1.39 ms |
| A waited read that arrives 0.15 ms after an unwaited one started | 0.28 to 0.37 ms longer | 0.20 to 0.22 ms longer |
| The unwaited read in that case | 0.03 to 0.04 ms longer | unchanged at the median |
| In the harness, native threads, the GPU computing | 0.77 ms an unwaited expert; 0.57 to 0.76 ms a waited one | |
| Rounds one after another with no pause (2.4) | 0.70 ms | 0.49 ms |

So a read is a start-up of 0.15 to 0.35 ms plus 0.35 ms an expert (0.5 as stored). The timeline of 15.3 differed in two ways:

1. **A lone unwaited read took 0.34 to 0.49 ms there; it takes 0.70 to 0.85.** That is over two layer steps, not one, so half as many fit behind a token's computation (17 a token where 15.3 had 34) and each arrives later.
2. **There, a waited read that followed a running read skipped the start-up. Measured, it loses 0.2 to 0.35 ms.** The channel is not serial, and not free to share.

**With measured read times. [loss measured; time from the timeline with measured reads]** Replay of the 8 answers, the files as they are. A waited group takes the time its read took, plus 0.33 ms when an unwaited read of the row is running; unwaited reads follow one another.

| Rule | Reads a token (waited + unwaited) | KL | Tokens/s | Waiting at the same KL | Gain |
|---|---|---|---|---|---|
| Waiting, exact | 102.4 | 0 | 13.8 | | |
| Waiting, μ = 16 / 12 / 8 / 5 | 65.5 / 45.3 / 19.2 / 7.6 | 0.077 / 0.120 / 0.210 / 0.454 | 19.3 / 24.3 / 38.0 / 53.1 | | |
| Mixed, μ_b = 16 | 65.3 + 12.5 | 0.065 | 18.1 | 18.2 | 0.99 |
| Mixed, μ_b = 12 | 45.2 + 16.2 | 0.084 | 22.3 | 20.0 | 1.11 |
| Mixed, μ_b = 8 | 19.7 + 17.7 | 0.149 | 33.6 | 27.6 | 1.22 |
| Mixed, μ_b = 5 | 7.9 + 17.2 | 0.275 | 47.6 | 41.1 | 1.16 |

**With one record per expert. [loss measured; time from the table above]** The same runs with a waited group of b experts taking 0.35 + 0.35 b ms and an unwaited expert 0.70 ms (the measured figures with pauses), or 0.15 + 0.34 b and 0.49 ms (rounds with no pause), and 0.2 ms for a waited read that meets a running one:

| Mixed, μ_b | With pauses: KL, tokens/s, gain | No pause: KL, tokens/s, gain |
|---|---|---|
| 16 | 0.072, 21.1, 0.97 | 0.066, 24.0, 0.99 |
| 12 | 0.089, 25.7, 1.10 | 0.082, 28.8, 1.11 |
| 8 | 0.157, 37.2, 1.17 | 0.130, 41.3, 1.26 |
| 5 | 0.251, 51.1, 1.20 | 0.215, 55.0, 1.18 |

A better layout makes everything faster (exact generation 13.8, 16.4, 18.9 tokens/s across the three timings) and leaves the mixed rule's gain where it was.

**A row that follows its own tokens. [measured]** Generation from the 8 prompts, 256 tokens each, measured read times. Each rule's row runs free; an exact row is fed its tokens and is its reference.

| Rule | KL to the exact model on its own text | Same top token | Tokens/s |
|---|---|---|---|
| Mixed, μ_b = 8 | 0.151 ± 0.046 | 91.2% | 33.1 |
| Waiting, μ = 8 | 0.233 ± 0.081 | 88.8% | 37.6 |

The replays of the same rules gave 0.149 and 0.210. Following its own tokens changes nothing: no drift builds up. At its KL the waiting rule would run at 27.8 tokens/s, so the gain is 1.19.

**What this says.**

- The gain of the mixed rule is set by one ratio: the time of a lone read over the layer step. At about 1 (15.3's assumption) it is 1.3 to 1.5 times. At 2.2 to 2.6, which is this SSD with a layer step of 0.325 ms, it is 1.1 to 1.25 times, and nothing at KL below 0.07.
- It would grow for a model whose layer step is longer for the same expert size (a larger dense part), and for a store whose lone read is shorter. It shrinks for larger experts.
- The texts of the free runs are in `ral_free_texts.json`.

**Not checked.** The engine was not built; the layer step is its measured 13 ms over 40 layers. The stand-in for one record was read as two adjacent ranges of 720 KB. The 0.33 ms of interference was measured with the GPU idle and applied as a constant. Eight answers, 2,056 tokens: the errors on KL are ± 0.02 to 0.08 over the answers, and the gains are ratios along curves with those errors. These runs read about 4.4 TB from the SSD, reads only.

---

## 16. Small trained surrogates

Added 2026-12-13. The user asked for quantities that are hard to compute in closed form and could be replaced by a small trained network. Two were tested. One is closed, one works in part.

### 16.1 Which positions are fragile: closed

The loss of a skipping rule is concentrated: under μ = 5 the worst 10% of positions carry 63% of the KL and the worst 25% carry 88% **[measured]** (`frag_pos.npz`, 10,205 positions of the 21 texts). So a network that named the fragile positions might let the rule read everything there and skip hard elsewhere.

**[measured]** A ridge probe on the model's own mixed streams after layer 3, 9 or 19, fitted on half the texts, puts 41 to 46% of the KL in its top quarter (chance 25%; the exact model's final entropy, which is not available in time, 52%).

**[measured]** On the model, with everything read at flagged positions and μ = 5 elsewhere (`frag_run.json`):

| Flag on a quarter of the positions | Reads | Log-loss increase | KL |
|---|---|---|---|
| The true worst quarter (an oracle) | 36.9 | +0.067 | 0.179 |
| The probe after layer 3, acting from layer 4 | 33.5 | +0.091 | 0.263 |
| The waiting rule at the same reads (between μ = 8 and 12) | 37 | about +0.057 | about 0.18 |

Even the oracle does no better than the plain rule. A position's loss is not caused at that position: it is built up by experts skipped at earlier positions, which the later ones attend to. Nothing a per-position flag can fix.

### 16.2 How much an absent expert will be needed: one number, and it can be learned in part

`surr.py`, on the recorded router scores (8,061 tokens, fitted on 5 texts, judged on the other 5), memory of 26 experts per layer, cost = reads + μ times the energy skipped per token.

**The whole of foresight is one number per expert. [simulated]** Let F be the energy an expert will carry over the next 8 tokens (the sum of its energy shares at the cells that name it). The rule "read an absent expert iff μ (p + F) > 1, evict the held expert with the least F" reaches 100% of the gain of the planned rule of section 14 at μ = 5, 8 and 12. So the planning of 12.5 and 14.1 is not needed; an estimate of F is.

**A small network estimates it. [simulated]** 5,121 parameters; inputs: the router's score of the expert now and at the last tokens, its rank, how often and how recently it was used, the layer. Nothing is run ahead. Its estimate correlates 0.67 with F on held-out texts.

| μ | No estimate (cost) | With the network's estimate | With the true F | Share of the gain |
|---|---|---|---|---|
| 5 | 62.0 | 52.2 | 43.1 | 52% |
| 8 | 77.9 | 70.0 | 55.5 | 35% |
| 12 | 93.4 | 84.6 | 65.8 | 32% |

For comparison: the requests of the last tokens used as the prediction gave 11% (14.1), the run-ahead under real timing 24 to 30% (14.6), and it cost a model pass. At equal energy skipped the network's rule needs about a fifth fewer reads (33.7 against 43 near μ = 8).

Not checked: the rule was not run on the model, so there is no loss figure; the features do not include the model's hidden state; one small network, six epochs, not tuned. The ceiling stays that of foresight: half the reads, 1.25 to 1.55 times in speed.

### 16.3 The theory of the need: an exact index, and what an estimate costs

`io-theory/need-index.pdf` (proofs; refereed once by an independent agent, corrections applied; the referee's brute-force scripts are in `io-theory/referee3/`), with a simulation in `need_index.py` (no training). Everything is also in the single file `io-theory/ssd-inference.pdf`.

- **[proved]** Price memory at ν per expert per token. For one expert the worth of having it in memory, its *need* D, obeys a one-line backward recursion: D_t = max(0, m − ν), with m = min(μp + D_{t+1}, 1) at a token that names it and m = D_{t+1} otherwise. The optimal schedule reads an absent named expert iff μp + D > 1 and keeps a held one iff D > 0.
- **[proved]** The priced problem is indexable, with one Whittle index for a held expert and a second, smaller one for an absent named expert. Every schedule with a fixed memory that starts empty costs at least the priced optimum minus νC(T−1). The rule simulated below is a fixed-price heuristic, not Whittle's rule.
- **[proved]** A rule acting on estimates pays at most the optimum plus the estimates' errors at the decisions whose sign they flip, with constant 1 and no margin assumption. So the thing to learn is the signed advantage (D), not the raw future energy F of 16.2.
- **[simulated]** On the held-out texts the fixed-price rule with D from the whole future costs 38.6, 50.5, 59.3 at μ = 5, 8, 12, against 43.2, 55.5, 65.8 for the plan from the next 8 tokens and 62.0, 77.9, 93.4 with no foresight: a further 22 to 24% of the gain. Caveats the referee raised: the price was the best of four on these same texts; with only the next 8 tokens the rule is worse than the plan (45.6, 58.3, 68.4); and the whole-future run also drops experts of zero need, so the two rows differ in two ways. The simulated system has a capped memory and a forced read, which the theorems do not cover.
- Open: the error bound for a memory of fixed size, and the asymptotic optimality of the index rule (conjectured).

Training is not done on this Mac. The setup for the estimator is in `train_need/` (data with the target the theory gives, a script for another machine, `SETUP.md`).

### 16.4 A proved ceiling for every choice of reads and evictions

`floor_need.py` (no training): the floor of 16.3, maximised over eleven prices, on the held-out texts with 26 experts held per layer. Cost is reads plus μ times the energy skipped, per token.

| | μ = 5 | 8 | 12 |
|---|---|---|---|
| Floor: no schedule can pay less **[proved]** | 32.7 | 41.8 | 48.8 |
| Fixed-price rule seeing the whole future **[simulated]** | 38.6 | 50.5 | 59.3 |
| Simple rule, no foresight **[simulated]** | 62.0 | 77.9 | 93.4 |

- The simple rule is within a factor 1.86 to 1.91 of the floor; a rule that sees the whole future within 1.18 to 1.22.
- **So every method that only chooses which experts to read and keep, whatever it predicts or learns, is worth at most a factor 1.9 in this cost on this routing.** No breakthrough can come from that family.
- Without foresight the worst case is worse still: it is ski rental, so no rule that sees only the past is within less than 2 of the optimum on all inputs (1.58 with randomness) (**[published, unverified]**, recalled).
- The floor is for a given sequence of requests. The router makes the sequence. Training the routers alone (22 MB) to hold their experts is the one lever this bound does not cover; the design is in `train_router/SETUP.md` and has not been run.

### 16.5 Closed-form rules in the replacing family, on the model

Added 2026-12-14. The ceiling of 16.4 covers rules that skip experts on a fixed routing. Rules that let the router replace an absent expert change the routing and are outside it. All of the following are closed-form, need no training, and were run on the model (`late.py` mode `rs`; 21 texts, 10,541 tokens, 26 experts held per layer).

**[measured]** Replace (raise the score of experts in memory by β), skip (drop an absent expert when μp ≤ 1), and their mix lie on one curve:

| Rule | Waited reads a token | Log-loss increase | KL |
|---|---|---|---|
| Replace, β = 0.5 / 0.75 / 1.0 | 32.7 / 19.5 / 11.7 | +0.029 / +0.078 / +0.179 | 0.164 / 0.248 / 0.383 |
| Replace β = 0.5, then skip at μ = 12 / 8 | 26.5 / 20.0 | +0.044 / +0.080 | 0.193 / 0.253 |
| Replace β = 0.25, then skip at μ = 12 | 37.0 | +0.027 | 0.154 |
| Skip only, μ = 16 / 12 / 8 (15.3) | 66.2 / 46.3 / 20.9 | +0.020 / +0.036 / +0.092 | 0.097 / 0.143 / 0.244 |

**[measured]** Admitting an expert only at its second request within 16 tokens (the LRU-2 idea) is much worse: 15.5 reads at KL 0.62.

**[measured]** Reading behind the computation the experts the router wanted and did not get (not applied at this token; in memory for the next) helps every rule at no waiting:

| Rule | KL without | With 17 a token | With 34 a token |
|---|---|---|---|
| Replace, β = 0.75 | 0.248 | 0.236 | 0.213 |
| Replace, β = 1.0 | 0.383 | 0.355 | 0.311 |
| Skip, μ = 8 | 0.244 | 0.224 | 0.204 |
| Skip, μ = 5 | 0.451 | 0.402 | 0.337 |

17 a token is what fits behind a token's computation with the read times measured on this SSD (15.8), 34 with one record per expert read back to back. At equal KL that is about 1.1 times in speed, in line with 15.8.

So in closed form the frontier is one curve, about 20 waited reads at KL 0.21 to 0.25 and 33 to 46 at KL 0.14 to 0.16, moved a little by reading behind. Whether a replacing rule can do much better is Problem B: no floor is known for that family.

### 16.6 Exact gains: one record per expert, measured on real records

Added 2026-12-16. `mkrec.py` wrote a real one-record file for two layers (512 experts, 705 MB, in the scratch folder, deleted after the timing): each expert's nine slices one after another, padded to whole 16 KB pages. Same experts, same benchmark, cold, native threads (`overlap.c`, `rounds.c`).

**[measured]**

| | As the build stores an expert (9 ranges) | One record |
|---|---|---|
| One expert, 2 ms between reads | 0.80 to 0.82 ms | 0.59 to 0.61 ms |
| A cell's 2 / 3 experts together | 1.29 / 1.78 ms | 0.91 / 1.24 ms |
| One expert, reads one after another (median) | 0.70 ms | 0.48 ms |
| A waited read that meets a running one | 0.31 to 0.37 ms longer | 0.17 to 0.19 ms longer |

A read is 0.31 + 0.49 b ms as stored and 0.27 + 0.32 b ms as records (b experts in the cell): 1.4 times faster, and nothing about the model changes. The stand-in of 15.8 (0.70 ms alone) was pessimistic; real records take 0.59.

**[simulated from these times and the reads and cells counted in 15.8]** A tenth of the experts in memory:

| | As stored | One record | Gain |
|---|---|---|---|
| Exact generation | 13.5 tokens/s | 18.1 | 1.34 |
| Waiting rule, KL 0.12 | 23.9 | 30.0 | 1.26 |
| Waiting rule, KL 0.21 | 37.6 | 43.9 | 1.17 |

- **Further exact steps** *(measured afterwards in 17.5: 0.03 to 0.07 ms a cell for the first, nothing for the second)*, **not measured here:** computing a cell's present experts while its absent ones are read would save up to 0.16 ms in each of the 35 cells a token that read (exact generation to about 20 tokens/s); an I/O thread that never sleeps brings the start-up from 0.27 to about 0.16 ms.
- **Entropy coding does not pay on this SSD.** It saves 15% of an expert's bytes, 0.05 ms at the SSD's rate, and the expert must then be decoded before the GPU can use it; a decoder would need about 30 GB/s of output to break even. Not measured; the arithmetic is against it.
- The whole build as records is a file of 14.8 GB. It is needed only to run an engine on it, and was not written.

### 16.7 The hardware law, and where a factor of ten is

Added 2026-12-16. The user asked for theorems adapted to this hardware and for ten times, not 1.3.

**The law. [measured constants]** A token takes T = Lτ + Σ over the cells that read of (a + b·n), n the experts the cell waits for. On this Mac: Lτ = 13 ms; (a, b) = (0.31, 0.49) ms as the build stores an expert and (0.27, 0.32) ms as one record (16.6).

**Theorem (ceiling). [proved]** Whatever is read, skipped, replaced, predicted or delivered late, T ≥ Lτ. So no method is faster than 77 tokens/s, and the gain over a baseline with time T_B is at most T_B / Lτ.

| Baseline | Tokens/s | Largest possible gain |
|---|---|---|
| Experts streamed with no cache, as stored (what published engines do: 4 to 10 tokens/s) | 5.5 | 14.0 |
| No cache, one record per expert | 7.9 | 9.7 |
| Exact, a tenth of the experts in memory, as stored | 13.5 | 5.7 |
| Exact, a tenth in memory, one record | 18.1 | 4.2 |

**Corollary. [proved]** Ten times over exact generation with a cache is impossible on this machine unless the computation itself gets faster: it would need 7.4 ms a token and the computation alone is 13. Ten times over streaming without a cache needs the reads of a token to fit in 5.2 ms: a·(cells that read) + b·(reads) ≤ 5.2.

**[loss measured, time from the law]** A fifth of the experts in memory, one record per expert, the closed-form rules of 16.5 (`law_cap51.json`):

| Rule | Waited reads | Log-loss increase | KL | Tokens/s | Over streaming with no cache |
|---|---|---|---|---|---|
| Exact (LRU) | 61.6 | 0 | 0 | 25.0 | 4.5 |
| Replace, β = 0.25 | 27.2 | −0.000 ± 0.004 | 0.089 | 38.7 | 7.0 |
| Replace, β = 0.5 | 14.8 | +0.028 ± 0.010 | 0.151 | 49.5 | 9.0 |
| Replace β = 0.75, reading behind | 9.2 | +0.060 ± 0.011 | 0.209 | 56.9 | 10.3 |
| Replace β = 1.0, reading behind | 5.8 | +0.118 ± 0.019 | 0.307 | 62.6 | 11.4 |

So the factor of ten exists against streaming without a cache: 5.5 tokens/s to 57 at +0.06 nats, nine times at +0.03, seven times with no measurable change in log-loss. All of it is closed-form: a cache of a fifth, one record per expert, the router's bias, reading behind. It is on the timeline, not in an engine.

Not checked: three tenths in memory (that pass was stopped by the memory guard when another session's work made swap grow; nothing of mine was the cause, and I did not rerun while that session was working).

### 16.8 The exact problem: same quality, only speed

Added 2026-12-16. The user fixed the goal: the model's output must not change. Baseline: the exact model, with what does not fit in memory read from the SSD. From here on only exact methods count; every rule that skips or replaces an expert (sections 11 to 15, 16.5, 16.7) is outside the goal.

**What is free in an exact run. [proved]** The output depends only on the experts applied, and an exact run applies exactly the experts the routers name. So two things can be chosen without touching the output: which experts stay in memory, and which experts are read early. A wrong choice of either costs time and never quality. Every estimate, guess or learned predictor is therefore safe to use for these two choices.

**Theorem (exact ceiling). [proved]** With memory for C experts per layer, a token takes at least max(Lτ, b·m\*(C)), where m\*(C) is the fewest reads per token of any eviction rule (furthest next use) and b the time per expert read. Reads can hide behind the computation only if they are issued early enough, and no eviction rule reads less than m\*.

**[measured]** `spec_route.py`: speculative routing, exact. While a layer waits for its absent experts, the next layer's attention and router are run on the stream as it is without them, and the experts that router names are prefetched. On the real model the guess names 93 to 97% of the next layer's true experts. Time from the law of 16.6 (records):

| Experts in memory | As stored, waiting (today) | One record | One record + speculative routing | Ceiling of the theorem |
|---|---|---|---|---|
| A tenth | 13.5 tokens/s | 18.0 | 19.4 | 54 |
| A fifth | 19.4 | 25.0 | 28.1 | 77 |
| Three tenths | 26.2 | 32.4 | 36.7 | 77 |
| Four tenths | 32.6 | 39.1 | 43.8 | 77 |

- Exact gain so far: 1.34 to 1.45 times, with no change to the output.
- Speculative routing guesses well and gains only 1.08 to 1.13: its guess comes half a layer step (0.16 ms) before the true router, and a read takes 0.6 ms or more. To hide a read the guess must come two to three layers early.
- What is left to the ceiling is a factor 1.8 to 2.8. It has two sources: eviction (LRU reads about twice what the best rule reads, 5.2) and lead time. Both are among the free choices above.

Not checked: guesses two and three layers ahead; eviction by an estimate of the need in an exact run; an engine.

### 16.9 Guessing several layers ahead (exact): first numbers, full run pending

Added 2026-12-16. `spec_deep.py`: while the exact pass waits for a layer's absent experts, the idle GPU runs the following layers ahead on the stream as it is, up to four layers, and what their routers name is prefetched. The output stays exact.

**[measured, 2 texts, 1,024 tokens only]** Share of a layer's true 8 experts named by the guess made d layers before: 93.4%, 91.4%, 89.9%, 88.3% for d = 1, 2, 3, 4. The guess holds up with depth.

**[simulated, same 2 texts, a tenth of the experts in memory]** Waiting for every read: 17.7 tokens/s. Run-ahead of depth 1, 2, 3, 4: 18.9, 18.3, 17.7, 17.0. Deeper is not faster here, and the reason is not the guess.

**Which lever, by memory size. [proved, from the ceiling of 16.8]** With one channel a token takes at least max(Lτ, b·R): the computation, or the reading. Reading can hide behind the computation only where b·R < Lτ, that is R below about 40 reads a token.

- With a tenth or a fifth of the experts in memory, LRU makes 104 and 62 reads. The channel is the limit whatever the lead; guessing ahead can gain at most about 1.5 and 1.3. The lever there is fewer reads: eviction.
- From about three tenths up (38 reads and fewer) the computation is the limit and lead time is the lever. That is where depth should pay.

The runs on all 21 texts with a fifth and four tenths in memory were stopped three times by the memory guard: another session was running a model on this Mac (free memory fell to 14% while this script held 3.6 GB). They are to be rerun when the machine is free.

### 16.10 Exact eviction in closed form

Added 2026-12-16. `evict_exact.py` (CPU only, nothing fitted): every named expert is read and applied, so only the choice of what to evict differs between rules, and it never changes the output. Recorded routing, 8,061 tokens, reads per token.

**[simulated]**

| Experts in memory | LRU | LRU-2 | Recency and frequency in one number (LRFU, λ = 0.02 to 0.05) | The same counting the router's near-misses | Lowest router score now | Best possible (needs the future) |
|---|---|---|---|---|---|---|
| A tenth | 107.1 | 101.6 | 96.2 | 96.3 | 111.4 | 66.2 |
| A fifth | 61.8 | 57.7 | 54.2 | 55.4 | 77.8 | 32.9 |
| Three tenths | 36.9 | 33.8 | 32.4 | 34.2 | 55.9 | 19.3 |

- **The recency-and-frequency score makes 10 to 12% fewer reads than LRU**, exactly and for free: an expert's score is the sum over its past uses of 2^(−λ·age), and the lowest score is evicted. In the law of 16.6 that is about 1.07 times in speed.
- The router's own scores add nothing to it, and used alone they are worse than LRU.
- The best possible rule makes 38 to 48% fewer reads than LRU. Closed-form rules from the past recover about a quarter of that gap.

**Exact stack so far** (tenth and fifth of the experts in memory, times from the law): one record per expert 1.34 and 1.29, this eviction about 1.07, speculative routing 1.08 and 1.12. Multiplied, about 1.55 times over today's exact run, if they compose; they were not run together.

---

## 17. What the literature has (survey of 2026-12-16)

The user asked for the papers on inference from the SSD to be read. Three surveys by sub-agents (web only): 52 works on LLM and MoE inference from flash; neighbouring fields (embedding tables on SSD, disk-based search, caching and prefetching theory, speculative I/O); and theory (I/O complexity, cell-probe bounds, paging). Everything here is **[published]**; where a source was seen only as an abstract or a search result the sub-agents said so, and nothing was reproduced. Works are named with their arXiv numbers.

### 17.1 Exact methods, and what they give

| Exact technique | Who | Reported gain over a tuned on-demand cache |
|---|---|---|
| Explicit unbuffered reads instead of page faults | FlexInfer 2503.03777; llama.cpp RFC 23324; Expert Tiering 2612.15161 | 2.6 to 12 times over mmap paging; not a gain over what this report already does |
| One aligned block per expert, read into GPU-visible memory | SGLang SSD Expert Pack (2026); Expert Tiering | part of their 6.5 to 6.9 times over mmap baselines; this report measured 1.4 on real records (16.6) |
| Running the experts in memory while the absent ones load | Expert Tiering; ProMoE 2410.22134 | 1.09 to 1.30 |
| Prefetch from the next layer's router, corrected on a miss | AdapMoE 2408.10284; DALI 2602.03495; PreScope 2509.23638; Expert Tiering; DeepInfer-Mac 2610.36564 | 1.01 to 1.22; zero at the SSD's bandwidth limit |
| Eviction that imitates the best rule | FlashMoE 2601.17063 (learned); DeepInfer-Mac (cyclic layer order) | +7 to +22% tokens/s; +6 to +36% at very small memory |
| Lossless coding with parallel decoding | ZipMoE 2601.21198; DFloat11 2504.11651 | for 16-bit floats (70% of size); LZ4 on 4-bit experts was 13% slower (flash-moe) |
| A quantised shadow model that reveals the routing | OD-MoE 2512.03927 | 99.9% recall 3 to 4 layers ahead; 75% of fully cached speed, with 10 machines |
| Drafted tokens verified together | Expert Tiering | 17.6 to 30.0 tokens/s (1.7) on a 188 GB model; break-even in flash-moe |

- **Exact gains over a tuned cache on an SSD are 1.1 to 1.4 times in every paper found.** Every exact claim of 5 times or more is against page-fault paging, swapping, no cache, or a differently built system.
- The reason is the same in several of them: LRU misses 1.5 to 2.7 times as often as the best possible eviction across six models (Expert Tiering), 14% against 27% (FlashMoE). Prediction of the next layer is accurate (72 to 96%) and converts to 1.0 to 1.2 times, as measured here.
- The large published factors are lossy: routing biased to the cache (CECAR 2611.20119: 4.5 times; Cache-Prior 2412.00099: over 2), low-precision copies (HOBBIT, APRO-MoE, PagedMoE), or neuron sparsity with predictors (LLM in a Flash, PowerInfer-2).

### 17.2 Theory

- **Paging.** Under locality of reference no online rule beats LRU in the worst case (Albers, Favrholdt, Giel). Lookahead of the 8 requests of a cell is worth nothing against a memory of thousands (Albers: ratio k − l). With predictions the ratio falls with the prediction error (Lykouris and Vassilvitskii; Rohatgi; Wei: 1 + 2ε for error ε relative to the optimum). All of it is capped by the best eviction, about half of LRU's reads here.
- **Stochastic caching.** With gaps of decreasing hazard rate, which heavy-tailed gaps are, the optimal rule from the past keeps an item while its estimated hazard is above a threshold (arXiv 2412.00279). It equals LRU when all items share one gap law.
- **Prefetching with one disk** (Cao, Felten, Karlin, Li; Kimbrel et al.; Albers, Garg, Leonardi): with the future known, simple aggressive prefetching is within 1 + F/K of the optimal elapsed time, about 1% here. The schedule is not the problem; knowing the future is.
- **Reading less of an expert exactly.** No result found. Cell-probe bounds with a read-only matrix and r bits of side information give t·r = Ω(n³) for Boolean products (Chakraborty, Kamma, Larsen) and do not forbid fewer probes for real products; no algorithm exists. Table kernels for low-bit weights (T-MAC, Mailman) save arithmetic, not bytes. Coded computation needs many machines that compute.
- **Sparse inference I/O** (Gleinig, Ben-Nun, Hoefler 2301.01048): every weight is read at least once per inference when memory keeps nothing; says nothing about a cache across tokens.

### 17.3 What this changes

- Nothing in print contradicts the ceiling of 16.8, and nothing exact in print exceeds 1.4 times over a tuned cache. The exact stack of this report (records, eviction by recency and frequency, speculative routing) is at the published frontier.
- **[simulated]** The first of the three ideas below was then tried (`alloc_layers.py`, shares fitted on half the texts and judged on the other half): an uneven split of memory across layers makes 0%, 2% and 6% fewer reads at a tenth, a fifth and three tenths in memory. The layers differ little.
- Three exact ideas from the survey were not yet tried here: an uneven split of memory across layers by measured miss curves (AdapMoE, ZipMoE, Bandana); a quantised shadow model for routing several layers ahead (OD-MoE); drafted tokens verified together (the only exact technique in print above 1.5 times on SSD decode, which the user has set aside).

---

### 17.4 Three exact ideas tested after the survey

Added 2026-12-16. All exact (the output cannot change); times from the law of 16.6 with one record per expert.

**Eviction by estimated hazard. [simulated]** `evict_hazard.py`: each expert's gaps are fitted online with the closed-form Lomax estimate and the expert least likely to be used soon is evicted, the rule theory names as optimal from the past for heavy-tailed gaps. Reads per token at a tenth, a fifth and three tenths in memory: 96.7, 56.7, 34.8, against LRU 107.1, 61.8, 36.9 and the recency-and-frequency rule of 16.10 at 96.2, 54.5, 33.4. It beats LRU by 6 to 10% and does not beat the simpler rule. Closed-form eviction from the past tops out near 10 to 12% fewer reads.

**Run-ahead several layers deep. [measured on the model, 21 texts]** `spec_deep.py` (16.9), full runs. The guess made d layers before names 95.0 / 93.5 / 92.3 / 91.3% of a layer's true experts at d = 1 to 4 with a fifth in memory, and 96.8 / 95.7 / 94.9 / 94.2% with four tenths.

| Experts in memory | Waiting | Depth 1 | Depth 2 | Depth 4 |
|---|---|---|---|---|
| A fifth | 25.0 tokens/s | 27.0 | 26.9 | 26.3 |
| Three tenths | 32.4 | 34.8 | 35.2 | 35.1 |
| Four tenths | 39.1 | 41.5 | 41.9 | 41.9 |

1.06 to 1.09 times, and depth adds nothing. The guesses are good; the scheme can only guess while the pass is already waiting, so a miss after a stretch without misses always stalls.

**A guess that needs no waiting. [simulated]** `skip_guess.py`: the router of a layer 1, 2 or 4 layers ahead applied to the current stream (recorded in the trace). It names 71, 59 and 44% of the true experts, and prefetching from it is slower than waiting at every memory size (0.67 to 0.96 times): on one channel the wrong reads cost more than the right ones save. (A first run of this script indexed the guesses by the wrong layer and was discarded.)

**So for exact generation:** a good guess comes too late to hide a read, and an early guess is too poor to pay for its mistakes. The exact stack stays at one record per expert (1.3), eviction by recency and frequency (1.07) and speculative routing (1.08 to 1.13).

---

### 17.5 The two exact engineering steps, measured

Added 2026-12-16. Section 16.6 left two exact steps as estimates (about 1.2 times together). Both are now measured, and neither gives its estimate. The Qwen4 build was not loaded: another session's model server held 57% of memory (7 to 19% free during these runs), so the GPU part uses the engine's own expert kernels (`locals.moe` `experts_up`, `experts_down`) on made-up weights of Qwen4's sizes, 32 experts, 45 MB. That server may also have used the GPU; the GPU times below carry a noise of about 0.07 ms. Reads are real cold reads of a record file for layers 7 and 23 (738 MB, written by `mkrec.py`, deleted afterwards).

**Read threads that never sleep: no gain. [measured]** `spin.c`: the experts one cell waits for (1, 2, 4 or 8 records), from request to last byte, 400 trials each, with `dispatch_apply` (every earlier number), with threads of our own asleep on a condition variable, and with 8 threads that spin and never sleep.

| Records read | `dispatch_apply` | Own threads, asleep | Own threads, spinning |
|---|---|---|---|
| 1 | 0.57 to 0.58 ms | 0.60 | 0.57 to 0.60 |
| 2 | 0.96 | 0.95 | 0.88 to 0.89 |
| 4 | 1.65 | 1.62 | 1.58 to 1.60 |
| 8 | 3.01 | 3.01 | 2.97 to 3.00 |

Medians; two runs where a range is given. The differences are within 0.03 ms except at 2 records (0.07 ms). The idle time before the read (0.1 to 10 ms, caller asleep or spinning) changes nothing either. As the build stores them (9 ranges an expert) the result is the same: 0.81 against 0.78 ms for one expert, 3.92 against 4.07 ms for eight. The estimate of 16.6 (start-up from 0.27 to 0.16 ms) was wrong: the start-up is not a thread waking.

**Where the start-up cost is. [measured]** One read alone, by size (`spin.c`, median):

| Size | 16 KB | 64 KB | 256 KB | 512 KB | 1 MB | 1.5 MB (a record) |
|---|---|---|---|---|---|---|
| Time | 0.14 ms | 0.22 | 0.28 | 0.35 | 0.51 | 0.60 |

From 256 KB up this is 0.21 ms + 0.26 ms per MB (3.9 GB/s). The 0.2 ms is the SSD's and the kernel's answer time for a command: the smallest read already takes 0.14 ms. Splitting a record into 2 parallel reads brings one record from 0.57 to 0.53 to 0.55 ms; 4 or 8 parts give nothing. No thread arrangement removes it.

**Computing the present experts while the absent ones are read: 0.03 to 0.07 ms a reading cell, not 0.16. [measured, made-up weights, the engine's kernels]** `split_bench.py`. A cell with n of its 8 experts absent, from the router's result to the stream evaluated; "wait" reads and then computes all 8 in one GPU call; "overlap" starts the read, computes the 8 - n present ones meanwhile, and after the read computes the n and adds all 8 in their order (each expert's output comes from one kernel either way, so the sum has the same bits).

| Absent | Wait | Overlap | Saved |
|---|---|---|---|
| 1 | 1.02 ms | 0.99 | 0.03 |
| 2 | 1.49 | 1.42 | 0.07 |
| 3 | 1.75 | 1.72 | 0.03 |
| 4 | 2.11 | 2.07 | 0.04 |
| 6 | 2.81 | 2.88 | -0.07 |
| 8 (nothing to overlap) | 3.64 | 3.57 | 0.07 |

The last row has no split at all and shows the noise. Why the estimate failed: an expert's computation is 0.019 ms on the GPU (40 cells in one call: 0.109 ms a cell for 1 expert, 0.242 for 8), so the 7 present experts are 0.13 ms; but the second GPU call the split needs costs about as much (a cell's call alone: 0.23 ms for 1 expert, 0.35 for 8). At 26 reading cells a token (a fifth in memory) 0.04 ms a cell is 1.1 ms of 37.7: **1.03 times at most, inside the noise.**

**Two costs this exposed. [measured, same set-up, noisy]**
- A GPU call after the GPU stood idle costs more: 0.45 to 0.53 ms for a cell of 8 experts after 0.6 to 10 ms idle, against 0.31 to 0.35 ms back to back (`idle_bench.py`). In a cell that read, the time after the read's last byte was 0.38 to 0.60 ms. Keeping the GPU busy with tiny calls during the wait removes about 0.07 to 0.1 ms after a plain idle gap, but with a real read it is no faster (0.98 against 0.94 ms at 1 absent, 3.78 against 3.65 at 8): the tiny call in flight when the read ends costs what it saves.
- One GPU call a layer instead of one for many layers costs 0.11 ms a layer (0.351 against 0.242 ms a cell), 4.4 ms a token. Exact generation from the SSD needs every router's result on the CPU before the reads, so it cannot hand layers over without waiting as the engine does in memory (its source gives the same figure: 4.5 ms of Python a token hidden behind the GPU, 17.4 ms a token when not hidden). **The law's 13 ms for the computation assumes this cost hides behind the reads; if it does not, every exact speed in 16.8 and 17.4 is lower by 4.4 ms a token** (for example 39.1 tokens/s becomes 33.4 with four tenths in memory). Not measured on the model. *(Measured next: it is 9.3 ms, not 4.4.)*

**The waited call on the real engine: 9.3 ms a token. [measured on the model]** `waited_call.py`, Qwen4-35B-A3B whole in memory (17.5 GB, loaded for this because the stand-in layers cannot show the engine's own cost), nothing read from the SSD, one request, 120 timed tokens an arm. One round: the memory guard stopped the run before the second (7% free), and I did not override it. Spread within the round is small (90th percentile within 1.7 ms of the median).

| Arrangement | ms a token (median) | Tokens/s |
|---|---|---|
| Engine as it runs (layers handed over without waiting) | 14.25 | 70.2 |
| The CPU waits at the end of every layer | 25.66 | 39.0 |
| Engine with each layer's operations made by Python | 14.15 | 70.7 |
| The CPU waits for every router's result and copies the experts' numbers | 23.45 | 42.6 |

- Waiting for each router costs **9.3 ms a token, 0.23 ms a layer**, twice what the stand-in layers showed. It is not Python's building time (the uncompiled engine is as fast as the compiled one): it is the GPU standing idle through each round trip to the CPU.
- An exact engine that reads from the SSD on the router's word pays this before any read. **Corrected exact speeds** (one record per expert, waiting; the law of 16.6 plus 9.3 ms): 15.4 / 20.3 / 24.9 / 28.7 tokens/s with a tenth, a fifth, three tenths and four tenths in memory, where 16.8 gave 18.0 / 25.0 / 32.4 / 39.1. With everything in memory such an engine makes 42.6 tokens/s, not 70. The gains of eviction and speculative routing are ratios of reading time and stand as measured.
- **Building ahead of the wait does not remove it. [measured on the model, three rounds]** `waited_call2.py`: the router's work is handed over at once, the CPU builds the rest of the layer and the next layer up to its router while the GPU computes, and only then waits for the router's result, so that what follows is ready to hand over the moment the result is seen. Medians of the three rounds: 21.8 / 24.2 / 23.6 ms a token, against 24.0 / 23.1 / 23.1 for the plain wait at every router, 13.1 / 14.6 / 13.2 for the engine as it runs, and 13.6 / 13.6 / 13.6 for the same hand-overs with no wait. So the cost is the wait itself: about 0.25 ms for each round trip from the GPU to the CPU and back, 40 a token, whatever the CPU does meanwhile. (Loading the build grew swap by 153 MB this time; the user had allowed up to 600 MB for the load.)
- **[conjectured, not tested]** The wait is needed only in a layer that misses. If the GPU checked the experts' presence itself and the CPU were told only of a miss, the cost would fall to 0.23 ms a reading cell: 3.1 ms a token at four tenths (13.5 reading cells), 6.1 ms at a fifth (26.4). MLX has no call that tells the CPU of a result without waiting for it, so this needs a thread that waits beside the building thread, or a kernel path of its own.

**Several requests at once do not share reads. [simulated]** `multi_stream.py`: B requests on different texts of the recorded routing, one memory of experts for all, a cell reading together what its B rows miss; step time by the law, the engine's step in memory 13.0 ms for one request and 48.5 for 8 (measured), interpolated between.

| Experts in memory | 1 request | 2 | 4 | 8 |
|---|---|---|---|---|
| A fifth | 26.5 tokens/s in all (54.9 reads a token) | 26.0 (76.1) | 23.2 (104.3) | 20.9 (126.6) |
| Three tenths | 34.8 (32.9) | 34.8 (47.4) | 31.3 (69.4) | 28.3 (87.3) |
| Four tenths | 43.1 (20.4) | 44.5 (30.2) | 40.7 (46.5) | 37.6 (59.9) |

Requests on different texts compete for the memory: reads per token rise with each request added, and the total speed does not rise. (One request here is 26.5 against 25.0 in 17.4 because the texts are joined end to end and the memory is not emptied between them.)

**What this settles.** With one record per expert the time of an exact token at a fifth in memory is, by the measured law, 13 ms of computation, 17.6 ms of bytes at the SSD's rate (54.9 reads at 0.32 ms) and 7.1 ms of answer time (26.4 reading cells at 0.27 ms). Neither engineering step touches the bytes, and the answer time is the device's. The only exact handles left on the bytes are which experts are in memory (17.4: at most 38 to 48% fewer reads with the best possible eviction, 9 to 12% reached) and the size of the memory itself.

---

### 17.6 A prompt read layer by layer: each expert once, exact

Added 2026-12-19. Generation needs token t before token t + 1, so every generated token pays its own reads. A prompt's tokens (the user's text, a tool's result, a file) are all known, and that changes the cost.

**The method.** The whole prompt goes through a layer at once. Each expert any of its tokens names is read once, applied to every token that names it, GROUP experts at a time (as many as the memory holds), each (token, expert) output kept; then a token's eight outputs are weighted and summed in their order. The next layer follows. The memory size no longer sets the number of reads.

**It is exact. [measured on the model]** `prefill_ssd.py`, Qwen4-35B-A3B with only the dense weights in memory, experts read cold from the build's files:

| Prompt | Group | Pair outputs that differ from all-at-once | Layer outputs that differ |
|---|---|---|---|
| README, 256 tokens | 51 | 0 of 81,920 | 0 of 40 |
| README, 1,024 tokens | 51 | 0 of 327,680 | 0 of 40 |
| `man tar`, 1,024 tokens | 26 | 0 of 327,680 | 0 of 40 |

An expert's output for a token does not depend on which other pairs share the call, so grouping gives the same bits as holding the whole layer.

**Reads. [measured on the model for 1,024 tokens; simulated on recorded routing for the rest]**

| Prompt tokens taken at once | Distinct experts a layer | Experts read a prompt token |
|---|---|---|
| 8 | 31 | 154.7 |
| 32 | 66 | 83.5 |
| 128 | 113 | 36.6 |
| 512 | 166 | 14.0 |
| 1,024 (model, two texts) | 189 to 212 | 7.4 to 8.3 |
| Any length | at most 256 | at most 10,240 / length |

Against a token at a time with recency-and-frequency eviction (`prefill_union.py`): 96.2 / 54.5 / 33.4 / 21.8 reads a token with a tenth, a fifth, three tenths and four tenths in memory.

**Time. [reads measured on this SSD; computation from the engine's documentation, in memory]** Whole layers read as records come at 4.5 GB/s, 0.32 ms an expert, for 66 to 256 experts with 4 to 16 threads, merged or not (`prefill_bulk.json`). So a 1,024-token prompt costs 2.4 to 2.7 ms of reading a token; a whole pass over the model costs 3.3 s whatever the length. The engine reads prompts at 690 tokens/s in memory (1.45 ms a token). One wait a layer, not one a token.

| Reading a 1,024-token prompt, a fifth in memory | ms a token | Tokens/s |
|---|---|---|
| A token at a time (13 computing + 24.5 reading + 9.3 waiting) | 46.8 | 21 |
| Layer by layer (1.45 computing + 2.6 reading) | 4.0 | 250 |

**About 11 times, and it grows with the prompt** (4,096 tokens: 2.3 ms a token). The read times inside `prefill_ssd.py` itself (4.5 and 8.4 ms a token, as stored, 10 experts a call) are not used: another session's benchmark was loading a model during those runs and the memory guard stopped one of them.

**Limits, stated plainly.**
- The gain is against reading the prompt as generation reads. An engine that maps the files and reads prompts in chunks already touches each layer about once a chunk; what is new here is that a small memory does not prevent it (grouping) and that the output is bit-identical.
- The engine's computation in groups was not timed; 1.45 ms a token is its ungrouped speed in memory.
- It does nothing for generated tokens. After it the cost of a session from the SSD is almost all generation: at a fifth in memory a generated token costs about 47 ms and a prompt token about 4.
- The same pass applies to any tokens known before the model runs. Tokens a grammar forces are such tokens; a verified draft would be too (set aside by the user).

---

### 17.7 Generated tokens: the floor, and a shadow pass tested against it

Added 2026-12-20. After 17.6 the cost of a session from the SSD is almost all generation, so this section asks what theory still allows there.

**The floor. [proved, with measured constants]** An exact generated token needs every expert its routers name, whole, in memory at its layer; nothing about a later token is known before this one ends. So the bytes read per token are at least the misses of the eviction rule in use times an expert's size, and with a read queue that never runs empty they move at the SSD's rate: T >= max(13 ms, 0.32 ms x reads a token). With the best closed-form eviction found (17.4):

| Experts in memory | Reads a token | Floor | Now (17.5, with waits) | Room |
|---|---|---|---|---|
| A tenth | 96.2 | 30.8 ms, 32 tokens/s | 15.4 tokens/s | 2.1 times |
| A fifth | 54.5 | 17.4 ms, 57 | 20.3 | 2.8 |
| Three tenths | 33.4 | 13 ms, 77 | 24.9 | 3.1 |
| Four tenths | 21.8 | 13 ms, 77 | 28.7 | 2.7 |

**No exact method reaches ten times on generated tokens with this build and this SSD.** The room that exists, two to three times, needs three things at once: every read issued early enough to run under the computation, no wait at the layers, and no answer time between reads. All three come down to knowing a token's requests before its exact pass reaches them.

**A shadow pass. [recall measured on the model, 21 texts; time simulated from the recorded requests]** `shadow_row.py`, `shadow_sim.py`. The same token is run a second time using only the experts in memory, so it never waits, reaches every layer early, and its routers name the experts to read. Its output is used for nothing else, so the result stays exact.

| Experts in memory | True experts the shadow names, layers 0-9 | Layers 30-39 | All |
|---|---|---|---|
| A tenth | 69.9% | 58.6% | 63.0% |
| A fifth | 79.2% | 69.3% | 74.0% |
| Three tenths | 86.0% | 76.4% | 80.9% |
| Four tenths | 89.5% | 79.9% | 84.4% |

Its errors build up layer by layer: a run-ahead of 1 to 4 layers from the exact stream named 91 to 97% (17.4). Time of a token, the shadow given a head start of 12 layers and the GPU whenever the exact pass is blocked (the best setting), each row's layer step 0.325 ms:

| Experts in memory | Waits | No shadow | Shadow | Shadow with perfect guesses, whole token ahead |
|---|---|---|---|---|
| A fifth | at every layer | 48.4 ms | 42.8 (1.13) | 35.5 (1.36) |
| A fifth | only at a miss | 45.4 | 38.2 (1.19) | 27.5 (1.65) |
| Three tenths | at every layer | 39.0 | 36.9 (1.06) | 35.2 (1.11) |
| Three tenths | only at a miss | 34.4 | 30.9 (1.11) | 26.2 (1.31) |
| Four tenths | only at a miss | 27.7 | 26.7 (1.04) | 26.1 (1.06) |

- **1.04 to 1.19 times as measured**, about what speculative routing gives (17.4), and the two use the same idle GPU time, so they do not add.
- **Even perfect guesses give at most 1.65 times**, because the shadow is a second pass over the token: what it saves in waiting it pays in computation. The floor above assumes the requests are known for free.
- If two rows in one GPU call cost 0.45 ms a layer instead of 0.65 (not measured for this pair), the shadow at a fifth reaches about 33 to 37 ms.

**What this says.** For generated tokens the three constants of the floor are the memory share, the SSD's rate and the size of an expert, and the reads a token follow from the model's routing. None is moved by reading more cleverly. What remains inside exactness: the stack of 17.4 and 17.5 (about 1.5 times over the build as stored), a shadow or speculative routing (1.1 to 1.2), and waiting only at a miss (3 to 6 ms a token, needs a Metal path). Outside this Mac: a router trained to hold its experts (`train_router/SETUP.md`), which lowers the reads a token themselves.

---

### 17.8 Tricks of the architecture with a published source (survey of 2026-12-20)

The user asked for tricks of the architecture of the kind FlashAttention is, with a published source, for streaming from the SSD. Three survey agents read the full text of fifteen sources of 2025 and 2026 this session. **Every published number below is [published, read by a survey agent through a summarising fetch; figures were not visible to it]** and was measured on other hardware; the last column is this Mac. Only [SSD-LLaMA](https://arxiv.org/abs/2609.18110), [Memory-Sovereign Inference](https://arxiv.org/abs/2608.23805), [The Other Half of the Memory Wall](https://arxiv.org/abs/2609.18063), [Expert Tiering on Unified Memory](https://arxiv.org/abs/2612.15161) and [llama.cpp pull request 31469](https://github.com/ggml-org/llama.cpp/pull/31469) (closed unmerged; its own commits contradict its headline number) read from an NVMe SSD; [PACER](https://arxiv.org/abs/2612.02987) is a simulator of flash on the package, [OD-MoE](https://arxiv.org/abs/2512.03927) says it avoids SSDs, [Ostinato](https://arxiv.org/abs/2611.11533) and [OLED-MoE](https://arxiv.org/abs/2609.33385) work from host memory.

| Trick | Source | Output unchanged | Published gain (their hardware) | Here |
|---|---|---|---|---|
| One read an expert: gate, up and down packed together | SSD-LLaMA §4.1; Expert Tiering `experts.bin`; LLM in a Flash | yes | 2.6× and 4.1× over the GGUF layout (SSD-LLaMA Fig. 12); only 4.0% on another model (Memory-Sovereign App. B) | a read of n experts 0.27 + 0.32 n ms against 0.31 + 0.49 n as stored **[measured, earlier]** |
| A prompt taken a layer at a time, rows grouped by expert, each expert read once | SSD-LLaMA §3.3; Expert Tiering §V-E; Other Half | yes | prefill 633 to 848 tokens/s against 2.8 (llama.cpp) and 200 (Strata) on a 188 GB model in 128 GB (Expert Tiering) | 17.6: 7.4 to 8.3 reads a prompt token against 54.5, the same bits **[measured]** |
| The GPU not handed a layer at a time: one graph, the host answers through flags, experts in memory computed during the reads | Expert Tiering §V-C; llama.cpp PR (KICK/WAIT with the shared expert between) | yes | 15.9 to 16.6 tokens/s, 1.04× (Expert Tiering §VII-F) | experts in memory during the read: at most 1.03× (17.5); waiting only at a miss: 17.9, 1.02 to 1.20× **[measured]** |
| The next layer's router applied one layer early, to order reads only | Expert Tiering §V-D; PACER §5.1; HOBBIT | yes (a wrong guess costs time only) | 16.6 to 17.6 tokens/s, 1.06×, SSD traffic 19.2 to 28.1 GB a request (Expert Tiering); 1.03 to 1.10×, and a perfect predictor only +10.7% (PACER §3, §7.1) | speculative routing 1.1 to 1.2× **[simulated from recorded requests, 17.4]** |
| A quantized shadow model run beside the model, aligned to its tokens and keys every token | OD-MoE §3.2 | unclear (not tested there) | recall 99.94% (16-bit shadow), 97.34% (8-bit), 95.67% (4-bit); without alignment about 45%; the shadow takes 45 of the 60 GB of GPU memory | a shadow from the experts in memory only: recall 63 to 84%, 1.04 to 1.19× (17.7). A whole second model does not fit where memory is the constraint |
| Lossless entropy coding of the stored codes, decoded on the GPU | SSD-LLaMA §4.1 (rANS); MINE; ZipNN | yes | SSD traffic −33.2% on 4-bit codes (SSD-LLaMA Fig. 8a); stock GPTQ and AWQ files compress to 85 to 91% (ZipNN) | this build's codes carry 85.4% of their stored size **[measured, below]**; no decoder for Metal is published, decode time not measured |
| Drafted tokens checked exactly, several in one pass | Expert Tiering (MTP); Memory-Sovereign App. A.1 | yes | 16.4 to 26.0, 17.6 to 30.0, 18.2 to 31.6 tokens/s: 1.6 to 1.7× (Expert Tiering Table V) | blocks do not cut reads (54.5 to 52.0 a token at blocks of four), they cut the layers that miss from 26.3 to 9.4 a token **[simulated, below]**. The user set drafts aside |
| Eviction by frequency; the clairvoyant rule as the bound | Expert Tiering §VIII; PACER; FlashMoE | yes | LRU 8.7% misses, Belady 4.0%, LRU with 16 tokens of lookahead 7.7% | recency-and-frequency rule; Belady 38 to 48% fewer reads **[simulated, earlier]** |
| A head trained to name the next token's experts, used as the routing | Other Half; Pre-gated MoE | **no** (routing replaced; quality 79.2 against 83.2) | Mac mini M4 Pro 24 GB, a 35B model: 20.4 tokens/s at 2.9 GiB (19.9 with the head off); 3.5 to 6.4 tokens/s on a 16 GB M2 | needs training: `train_router/SETUP.md` |
| Cold experts computed on the CPU where they lie | Ostinato §3.3 | no (97.7 to 99.35% of tokens agree) | host memory only, no SSD | does not apply |

**What the sources agree on.** No source claims a large exact factor on a token generated at a time. The large published factors are over a poor baseline (page faults, the stored layout) or on the prompt. On generated tokens each exact trick is worth 1.03 to 1.10 (ordering reads early), 1.04 (computing during reads) and 1.6 to 1.7 (drafts); PACER measures a perfect predictor at +10.7%. This matches the floor of 17.7.

**How many bits the stored codes carry. [measured on the build's files, 6 layers × 6 experts]** `code_entropy.py`. A 3-bit code carries 2.62 to 2.67 bits, a 4-bit code 3.69 to 3.72, and the same within one expert or one row; general coders reach only 0.93 to 0.97. The 16-bit scales and biases are 14% of an expert and compress to 0.57 to 0.61 (lzma). A whole expert entropy-coded is **0.854 of its stored size**. An exact coder would cut the read rate term by 15% and hold 17% more experts in the same memory. SSD-LLaMA's 33% is on other 4-bit codes. No measurement of decoding on an Apple GPU is published (MINE, ZipServ, DFloat11 are CUDA); on a CPU ZipNN reports 1.65 GB/s on an M1 Max, a third of this SSD's rate, so a CPU decoder would lose. Not built here.

**Blocks of known tokens. [simulated from the recorded routing]** `block_reads.py`. W consecutive tokens taken as one pass, each absent expert read once for the block, memory of a fifth:

| Tokens a block | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| Reads a token | 54.5 | 53.6 | 52.0 | 49.3 | 45.1 |
| Layers with a miss, a token | 26.3 | 16.6 | 9.4 | 4.9 | 2.5 |

Neighbouring tokens name experts the memory already holds, so a block saves almost no reads; it saves waits and device answer times. This is where the published gain of drafts on an SSD comes from, together with the computation several rows share.

### 17.9 Waiting only at a miss, measured on the engine

`miss_pattern.py`, `waited_miss.py`, `waited_miss_run.sh`. **[measured on the real engine; the misses replayed from recorded routing; reads are real cold reads of stand-in records]**

**What was run.** The whole build no longer loads on this Mac inside the memory guard (free memory fell to 6% and swap grew 918 MB; the run stopped itself). So the engine ran with its dense weights and the first 64 experts of every layer, each router's choice sent to one of those. Every kernel runs at its real size on real weights; the text written is not the model's. The control confirms the stand-in: 13.3 to 13.5 ms a token, the full engine's speed. A layer misses where the recorded routing missed under a memory of C experts a layer (120 consecutive tokens chosen nearest the average: 21.9, 33.4, 54.7, 96.2 reads a token in 14.0, 19.1, 26.2, 34.7 of 40 layers). At a miss that many records are read cold from a 738 MB record file (layers 7 and 23), then the work is handed over. In every arrangement the CPU sees every router's result.

- **wait**: the CPU waits for each router's result before the experts' work is handed over (what 17.5 measured).
- **spec, half a layer**: the experts' work is handed over first, then the CPU looks.
- **spec, one layer**: the whole next layer is handed over before the CPU looks at this layer's router. At a miss it reads, hands this layer's experts over again, puts the next layer's caches back and hands that layer over again. The second hand-over is built while the read runs.

The tokens written were identical to the engine's in every run (120 of 120), which checks the redo.

**Nothing missing:**

| Arrangement | ms a token |
|---|---|
| Engine in memory (CPU sees nothing) | 13.3 |
| wait | 24.4 to 30.6 |
| wait, one process kept spinning on the CPU | 22.8 |
| spec, half a layer | 21.9 to 22.6 |
| **spec, one layer** | **14.0 to 14.5** |

So the CPU can see every router's result for 0.7 to 1.2 ms a token, not 11 to 17, and no Metal path of its own is needed: MLX does it once a whole layer is in flight before the CPU looks.

**With the recorded misses (three rounds, mean ms a token; "rest" is the token less its reads):**

| Experts in memory | wait | spec, one layer | Gain | rest: wait | rest: spec |
|---|---|---|---|---|---|
| Four tenths | 36.2 (27.6 tokens/s) | 30.1 (33.2) | 1.20× | 23.6 | 18.0 |
| Three tenths | 40.5 (24.7) | 36.9 (27.1) | 1.10× | 23.7 | 19.4 |
| A fifth | 48.4 (20.7) | 47.4 (21.1) | 1.02× | 24.7 | 21.6 |
| A tenth | 62.1 (16.1) | 61.2 (16.3) | 1.02× | 26.7 | 24.5 |

The wait column is the first direct measurement of the exact baseline with reads; it agrees with the composed estimate of 17.5 (28.7, 24.9, 20.3, 15.4 tokens/s). Reads were 0.55 to 0.6 ms each in this run and 0.44 in the first (same file rewritten; not explained), and they ran 1 to 2 ms a token slower in the speculative arrangement, which is why a fifth gains 1.0 ms of the 3.1 it saves outside the reads.

**The law. [fitted to the twelve means above]** The time outside the reads is 14.1 ms + 0.29 ms × (layers of the token that miss) for the speculative arrangement, and 13.3 ms + about 0.26 ms × 40 when waiting. Both are one rule: **each time the GPU runs dry costs about 0.27 ms**, and waiting runs it dry at every layer, speculation only at a miss. Built after the read instead of during it, a miss cost 0.42 ms and the arrangement lost at a fifth and a tenth.

**What it leaves.** At a fifth in memory two thirds of the layers miss, so the saving is small exactly where reads dominate. The next step by the same law is fewer dry runs than missing layers: the layer handed over on speculation already computes the next router, so its absent experts can join the read under way (the speculative routing of 17.4, now without a pass of its own). Not measured together.

## Files in this folder

| File | What it is |
|---|---|
| `ssdbench.c`, `mmapchunk.c`, `rounds.c`, `evict.c`, `mkplan.py` | SSD benchmarks (read-only) and the cache-eviction helper |
| `rand_matrix.txt` | Raw output of the random-read matrix |
| `file2mlx.py` | File to MLX array timings |
| `layout.py`, `layout.json` | The build's tensors by role, size and file offset |
| `trace2.py`, `chat_texts.json`, `trace_run.log` | The layer-at-a-time trace recorder and its log |
| `trace.npz` (122 MB), `trace_meta.json` | Router logits and early guesses for 8,061 tokens |
| `analyze.py`, `analysis.txt`, `analysis.json` | Locality, cache policies, predictors |
| `sim.py`, `sim.txt`, `sim.json` | The event simulation of section 5.5 |
| `analyze2.py`, `stack.py`, `gaps.py`, `trace3.py` and their `.txt` / `.json` outputs | The addendum of section 7 |
| `order.py`, `jacobi.py`, `jacobi_run.log`, `jacobi.txt`, `jacobi.json`, `jacobi_*.npz` | The second addendum, section 8 |
| `exit.py`, `exit_run.log`, `exit.json`, `exit.npz` | Early-exit agreement by layer, section 9.2 |
| `io-theory/moe-io.tex`, `io-theory/moe-io.pdf`, `theory_numbers.txt` | The theory note of section 10 and the numbers in its tables |
| `soft.py`, `soft2.py`, `spec_*.json`, `soft*.json`, `soft*_run.log`, `soft2_*.log` | Reads against quality, section 11 |
| `soft3.py`, `soft3_*.json`, `soft3_*.log`, `expfunc.py`, `expfunc.json`, `expfunc2.json`, `softfloor.py`, `softfloor_fine.py`, `ski.py`, `plan_eval.py`, `plan_eval.json`, `floor_plan.py` and their `.txt` / `.log` outputs | Section 12: the larger sample, experts as functions, the floor with skipping, the schedule with foresight |
| `io-theory/referee/`, `io-theory/referee2/` | The two referee passes: scripts and `FINDINGS.md` |
| `shadow.py`, `shadow.json`, `shadow_run.log` | Section 13: does an expert act as a small affine map on its own inputs |
| `ra_policy.py`, `ra_trace_sim.json` | Section 14: the rule with a prediction, and its run on recorded routing |
| `ra_common.py`, `ra_exact.py`, `ra_gen.py`, `ra_chunk.py`, `ra_arms_*.json`, `ra_prompts.json`, `ra_*.log` | Section 14: token-by-token generation from the SSD, the run-ahead (idealised, under real timing, the window kind), the rounding check |
| `ra_p1.json`, `ra_dpilot.json`, `ra_o1pilot.json` | Section 14, real text: no prediction (21 texts), run-ahead and perfect prediction (3 texts) |
| `ra_g0.json`, `ra_g0_texts.json`, `ra_g1.json`, `ra_g2.json`, `ra_w1.json`, `ra_w2.json`, `ra_gcheck.json` | Section 14, generated text: the generation pass and its answers, perfect prediction, run-ahead, the window kind, the replay check |
| `ra_cost.py`, `ra_speed.py`, `ra_report.py` | Section 14: cost and share of the gain; reads and speed at equal loss |
| `ra_chase_sim.py`, `ra_chase_sim.json` | Section 14.6: a perfect prediction that reaches only as far as a run-ahead under real timing has got |
| `ra_exact.npz`, `ra_exact_tm.npz` (193 MB each) | The exact model's outputs and routing on the 21 texts, a layer at a time and token by token: the references |
| `ra_genset.npz` (90 MB) | The 16 generated answers: tokens, the exact model's outputs and routing |
| `late.py`, `late_spec_*.json`, `late.json`, `late_b.json` to `late_e.json`, `late_f_cap51.json`, `late_g_gen.json`, `late*.log` | Section 15.2 and 15.3: late delivery on the model (fixed lateness, never waiting, the mixed rule with its timeline, the ablation, a fifth of the experts in memory, the generated answers) |
| `units.py`, `units.json`, `units.log` | Section 15.4: rows of an expert as pages |
| `ra_late.py`, `rdlib.c`, `rdlib.dylib`, `ral_arms_*.json`, `ral_*.json`, `ral_*.log`, `ral_free_texts.json` | Section 15.8: the mixed rule in token-by-token generation from the SSD (native reads, background reads, late application); replays with simulated, measured and one-record read times; the free-running rows and their texts |
| `overlap.c`, `overlap` | Section 15.8: how a waited read and a read running behind the computation interfere on this SSD |
| `frag_pos.npz` (102 MB), `frag_pos.json`, `frag_flag_*.npz`, `frag_run.json`, `late_spec_pos.json`, `late_spec_frag.json` | Section 16.1: per-position loss, early-layer states, the probes' flags and the two-level rule on the model |
| `surr.py`, `surr.json`, `surr.log` | Section 16.2: the small network that estimates how much an expert will be needed |
| `io-theory/need-index.tex`, `io-theory/need-index.pdf`, `need_index.py`, `need_index.json` | Section 16.3: the need index, its proofs and its check on recorded routing |
| `late_spec_rs.json`, `rs_run.json`, `late_spec_fill.json`, `fill_run.json` | Section 16.5: closed-form replace, skip, admit and read-behind rules on the model |
| `spec_route.py`, `spec_route_cap*.json`, `spec_route_cap*.log` | Section 16.8: exact speculative routing on the model |
| `late_spec_law.json`, `law_cap51.json` | Section 16.7: closed-form rules with a fifth in memory under the record law |
| `spec_deep.py`, `spec_deep_cap*.log` | Section 16.9: exact run-ahead several layers deep (full runs pending) |
| `evict_exact.py`, `evict_exact.json`, `evict_exact.log` | Section 16.10: closed-form eviction rules for exact generation |
| `alloc_layers.py`, `alloc_layers.json` | Section 17.3: uneven split of memory across layers |
| `evict_hazard.py`, `skip_guess.py` and their `.json` / `.log` | Section 17.4: eviction by estimated hazard; prefetch from a guess that needs no waiting |
| `mkrec.py` | Section 16.6: writes a real one-record-per-expert file for chosen layers |
| `floor_need.py`, `floor_need.json` | Section 16.4: the proved floor on the held-out texts |
| `train_router/SETUP.md` | Design for training the routers to hold their experts (not run) |
| `io-theory/ssd-inference.tex`, `io-theory/ssd-inference.pdf` | Everything in one file: status, problems, proofs, ceiling, what to train |
| `train_need/` | Hand-over for training elsewhere: dataset, export script, training script (not run here), `SETUP.md` |
| `spin.c`, `rdrec.c`, `split_bench.py`, `idle_bench.py`, `multi_stream.py`, `waited_call.py` and their `.json` | Section 17.5: read threads that never sleep, read time by size, present experts computed during the read, GPU calls after idling, several requests at once |
| `prefill_union.py`, `prefill_ssd.py`, `prefill_bulk.json` and their `.json` | Section 17.6: a prompt read layer by layer, each expert once; bit-exact grouping on the model; bulk read rate |
| `shadow_row.py`, `shadow_sim.py`, `shadow_cap*.npz`, `shadow_sim*.json` | Section 17.7: a shadow pass on the experts in memory; its recall on the model and a token's time with it |
| `code_entropy.py`, `code_entropy_*.json` | Section 17.8: the entropy of the build's stored 3- and 4-bit codes, scales and biases |
| `block_reads.py`, `block_reads.json` | Section 17.8: reads and missing layers a token when blocks of known tokens are taken in one pass |
| `miss_pattern.py`, `miss_pattern.npz`, `miss_pattern.json` | Section 17.9: which layers of a token miss under each memory, from the recorded routing |
| `waited_miss.py`, `waited_miss_run.sh`, `waited_miss*.json`, `waited_miss*.log` | Section 17.9: waiting only at a miss on the real engine (a quarter of the experts in memory), with real cold reads |
| `io-theory/problems.tex`, `io-theory/problems.pdf` | The open problems and conjectures, formally |
