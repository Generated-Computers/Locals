# Training setup: the need network

**What to train.** A small regressor for the *need* of an expert: the share of its layer's output energy it will carry over
the next 8 tokens (report section 16.2, Problem F of `io-theory/problems.pdf`). The rule that uses it: read an absent
expert iff μ·(p + need) > 1; evict the held expert with the least need.

**Why.** With the true need the rule equals perfect foresight (half the reads at equal loss). A 5,121-parameter network
reached correlation 0.67 on held-out texts and a third to a half of that gain, in simulation.

**The target, from the theory.** `io-theory/need-index.pdf` proves that the optimal rule keeps an expert iff its need D is positive and reads an absent one iff μ·p + D > 1, and that acting on an estimate costs at most the estimate's error at the decisions whose sign it flips. So train on `k` (the signed advantage of keeping; D = max(0, k)), not on the future energy `y`. Judge by the last column the script prints, the mean cost of sign errors.

**Files.**
- `need_data.npz` (62 MB): `X_train` (1,243,200 × 13), `y_train`, `X_test` (1,336,320 × 13), `y_test`, `k_train`, `k_test` (targets at μ = 8, ν = 0.02), `feature_names`.
  One row per (token, layer, named expert) from 8,061 tokens of 10 texts; five texts to fit, five to judge.
- `export_need_data.py`: how the arrays were made from `../trace.npz` (no training; already run).
- `train_need.py`: PyTorch training script for another machine. **Not run here, so untested.**

**Run.**

    pip install torch numpy
    python train_need.py need_data.npz 64 k   # hidden width; target k (default) or y

**What counts as success.** Held-out correlation above 0.67 (R² above about 0.45). Each gain in the estimate should turn
into fewer reads; that conversion is the unproved part (ii) of Problem F.

**What would help most, and needs a run of the model to export.** The 13 features use only router scores and usage
history. The model's hidden state at the cell is not among them. Say so and the exporter can be extended to write it.

**Send back.** `need_net.npz` (weights with the input mean and scale). It can then be run in the simulation and on the
model here; that is inference, not training.
