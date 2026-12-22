"""Build the uses of the trace once: per text top-8 experts, weights, penalties. Saved for the other scripts."""
import numpy as np, sys
D = "/Users/you/locals/results/ssd-research/"
order = ["legal_license","chat_explain","python_stdlib","chat_russian","man_tar","chat_code","json_config","markdown_readme","chat_json","c_code"]
kind = sys.argv[1] if len(sys.argv) > 1 else "default"
z = np.load(D + "trace.npz")
tops, ws, lens = [], [], []
ties = 0; cells = 0
for n in order:
    lg = z[n + "/logits"]
    assert lg.dtype == np.float16 and lg.shape[1:] == (40, 256), (lg.dtype, lg.shape)
    lg = lg.astype(np.float64)
    if kind == "default": top = np.argsort(-lg, axis=-1)[..., :8]
    elif kind == "stable": top = np.argsort(-lg, axis=-1, kind="stable")[..., :8]
    else: top = (255 - np.argsort(-lg[..., ::-1], axis=-1, kind="stable"))[..., :8]      # ties to the higher index
    s = -np.sort(-lg, axis=-1); ties += int((s[..., 7] == s[..., 8]).sum()); cells += lg.shape[0] * 40
    g = np.take_along_axis(lg, top, -1); g = np.exp(g - g.max(-1, keepdims=True)); w = g / g.sum(-1, keepdims=True)
    tops.append(top.astype(np.int16)); ws.append(w); lens.append(lg.shape[0])
print("tokens", sum(lens), lens, "cells with 8th == 9th score: %.3f" % (ties / cells))
np.savez(f"uses_{kind}.npz", top=np.concatenate(tops), w=np.concatenate(ws), lens=np.array(lens))
