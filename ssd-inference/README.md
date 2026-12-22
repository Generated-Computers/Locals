# Running a model larger than memory from the SSD

Research, not engine code: nothing here is imported by Locals and no engine file is changed. The question is how
fast a mixture-of-experts model can generate when only part of its experts fit in memory and the rest are read from
the SSD, **with the model's output left exactly as it is** (same weights, same routing, nothing skipped or replaced).
The model is the Qwen4-35B-A3B build Locals makes (40 layers of 256 experts, 8 routed a token); the Mac has 24 GB and
an SSD that reads about 4.5 GB/s.

- [`REPORT.md`](REPORT.md): everything measured, in the order it was done. Every statement is marked measured,
  simulated, published, proved or conjectured. Published numbers are never mixed with numbers measured here.
- [`io-theory/ssd-inference.pdf`](io-theory/ssd-inference.pdf): the theory in one file (source beside it). The
  other notes in `io-theory/` are earlier working notes and three refereeing passes with their scripts.
- `train_router/SETUP.md`, `train_need/`: two training runs the results call for. Neither was run; they are set up
  to be run elsewhere.
- The scripts (`*.py`, `*.c`, `*.sh`) and their results (`*.json`, `*.txt`) sit beside the report, under the names
  its last section lists.

## What it found

| Question | Result | Kind |
|---|---|---|
| The exact baseline, experts read as they are named | 16.1, 20.7, 24.7, 27.6 tokens/s with a tenth, a fifth, three tenths, four tenths of the experts in memory (75 in memory) | measured (17.9) |
| The floor for a generated token | max(13 ms, 0.32 ms × reads): 32, 57, 77, 77 tokens/s. Room of two to three times, never ten | proved, constants measured (17.7) |
| A prompt read a layer at a time, each expert once | 7.4 to 8.3 reads a prompt token against 54.5; the same bits | measured (17.6) |
| Waiting for the GPU only at a layer that misses | 1.20, 1.10, 1.02, 1.02 times at four tenths to a tenth in memory; each time the GPU runs dry costs about 0.27 ms | measured (17.9) |
| Reads issued early from a guess of the routing | 1.04 to 1.19 times; at most 1.65 with perfect guesses when the guess is a pass of its own | recall measured, time simulated (17.4, 17.7) |
| Eviction | a recency-and-frequency rule in closed form; the clairvoyant rule makes 38 to 48% fewer reads | simulated |
| Lossless coding of the stored codes | they carry 0.854 of their stored size | measured (17.8) |
| What published systems report | no large exact factor on generated tokens | published, read by survey agents (17.8) |

Sections 11 to 16 of the report study the other side, where the output may change a little (a router that prefers
experts in memory, late delivery, small trained stand-ins). They are kept apart from the exact results.

## What is not here

- The recorded arrays (`*.npz`, `*.npy`, 718 MB: the routing of every token, activations, per-token losses). The
  scripts that write them are here; the report's last section says which script writes which file.
- The runs' logs (`*.log`, which this repository ignores) and two files of text the model generated during the runs.
- Compiled binaries. `rdlib.c` and `rdrec.c` build as dynamic libraries (`cc -O2 -dynamiclib`), the other `.c` files
  as programs.

## Running a script

The scripts were run from a checkout's `results/ssd-research` folder (git-ignored) and name it by its full path,
with the home folder written here as `/Users/you`. To run one, copy this folder there, or change `OUT` at the top of
the script, and point `BUILD` in `ra_common.py` at a Qwen4 build. Scripts that load the model check free memory
first and stop themselves; `waited_miss.py` loads the engine with a quarter of each layer's experts so that it fits
beside other work.
