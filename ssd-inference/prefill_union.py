"""(prefill_union.py) A PROMPT READ LAYER BY LAYER. Generation needs token t before token t + 1, so every token pays its
own reads. A prompt's tokens are all known: a layer can take W of them at once, read each expert any of them names
ONCE, apply it to every token that names it (in groups that fit the memory, each token's eight outputs kept and summed
in their order: the same bits), and go to the next layer. Reads a prompt token = sum over layers of the distinct experts
of a window of W tokens, divided by W. From the recorded routing (trace.npz, ten texts, 8,061 tokens), windows inside
one text. Time by the law: 0.32 ms an expert at the SSD's rate (records); the 0.27 ms answer time once a layer and window.
Compared with reading the prompt as generation would, a token at a time, memory of C experts, recency-and-frequency
eviction. CPU only."""
import numpy as np, json
OUT = "/Users/you/locals/results/ssd-research"; K, E, A, Bb, LAM = 8, 256, 0.27, 0.32, 0.05
z = np.load(OUT + "/trace.npz"); names = [k[:-7] for k in z.files if k.endswith("/logits")]
tops = {n: np.argsort(-z[n + "/logits"], axis=-1)[..., :K] for n in names}
res = {"window": {}, "token_by_token": {}}
print("texts:", {n: len(v) for n, v in tops.items()})
for W in (1, 8, 32, 128, 512, 100000):
    reads = 0; toks = 0; cells = 0
    for n, top in tops.items():
        T = len(top)
        for s in range(0, T, W):
            w = top[s: s + W]; toks += len(w)
            for i in range(40): reads += len(np.unique(w[:, i])); cells += 1
    r = reads / toks; ms = Bb * r + A * cells / toks
    res["window"][W] = dict(reads=r, ms=ms, distinct_per_layer=reads / cells)
    print(f"window {W if W < 100000 else 'whole text'}: {r:.2f} reads a prompt token ({reads/cells:.0f} distinct experts a layer and window), {ms:.2f} ms of reading a token", flush=True)
for C in (26, 51, 77, 102):
    reads = 0; cells = 0; toks = 0
    for n, top in tops.items():
        T = len(top); toks += T
        for i in range(40):
            cached = np.zeros(E, bool); last = np.full(E, -1e9); crf = np.zeros(E)
            for t in range(T):
                tr = top[t, i]; m = int((~cached[tr]).sum()); reads += m; cells += m > 0; cached[tr] = True
                crf[tr] = crf[tr] * np.exp2(-LAM * (t - last[tr])) + 1.0; last[tr] = t
                over = int(cached.sum()) - C
                if over > 0:
                    sc = crf * np.exp2(-LAM * (t - last)); cand = np.where(cached)[0]; cand = cand[~np.isin(cand, tr)]
                    cached[cand[np.argpartition(sc[cand], over - 1)[:over]]] = False
    ms = (Bb * reads + A * cells) / toks; res["token_by_token"][C] = dict(reads=reads / toks, ms=ms, ms_with_waits=ms + 9.3)
    print(f"a token at a time, memory {C}: {reads/toks:.1f} reads a token, {ms:.1f} ms of reading (+ 9.3 ms of waits)", flush=True)
json.dump(res, open(OUT + "/prefill_union.json", "w"), indent=1)
