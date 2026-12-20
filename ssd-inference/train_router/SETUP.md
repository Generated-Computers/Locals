# Training setup: a router that holds its experts

**Why this one.** Section 16.4 of the report proves, on recorded routing, that every way of choosing which experts to
read and keep is within a factor 1.9 of the simple rule. That bound is for a *given* sequence of requests. The only thing
left that can move it is the sequence itself, and the router makes the sequence. Untrained, biasing the router toward
experts in memory already gives 3.2 times fewer reads for +0.027 nats (section 12.1). Training should do better, and it
touches only the routers: 40 matrices of 256 × 2,048, 21 million parameters, 22 MB, always in memory.

**What to train.** Only `model.language_model.layers.{i}.mlp.gate.weight` for the 40 layers. Everything else frozen.

**Loss, per token t.**

    L = KL( teacher(x_≤t) || student(x_≤t) )  +  λ · Σ_layers  switch_ℓ(t)

- teacher: the unmodified model; student: the same model with the trainable routers.
- switch_ℓ(t): a differentiable count of experts entering the top 8 at token t that were not in the top 8 at token t−1
  at layer ℓ. A workable form: with s = softmax(router logits / τ) and m_t = top-8 soft mask (e.g. sigmoid((logit − 8th
  largest logit)/τ)), switch = Σ_e relu(m_t(e) − m_{t−1}(e)).
- A stronger variant matches the cache: keep an exponential moving average c_t = ρ c_{t−1} + (1−ρ) m_t (ρ ≈ 0.9) and
  penalise Σ_e m_t(e) · (1 − min(1, c_{t−1}(e)/θ)): requests for experts that were not used recently.
- λ is the dial: sweep it to trace reads against loss.

**Data.** Any few million tokens of the text the model will be used on; the teacher's outputs are the labels, so no
labelled data is needed. Sequences of 1–2 k tokens (the penalty needs consecutive tokens).

**Compute.** The full model must run forward and backward through frozen experts, so this needs a machine that holds the
model (the 3-bit build is 17.5 GB; with activations for backprop, 48 GB or more is comfortable). Gradients are needed only
for the 40 router matrices; straight-through or the soft mask above for the top-8 selection.

**What counts as success.** Run the trained routers through the existing measurement here (inference only):
`late.py` with the waiting rule gives reads per token and KL to the *original* model. Baselines on the same texts, a tenth
of the experts in memory: 46 reads at KL 0.143, 21 reads at 0.244 (skipping); 33 reads at +0.029 nats (untrained bias).
A trained router that reaches 10 reads at the loss where these need 33 to 46 is the breakthrough the note asks for.

**Send back.** The 40 gate matrices as one `.npz` (keys `layer{i}`), float16 is enough.

**Not tested.** Nothing in this file has been run; the loss forms are a design, not a result.
