"""(code_entropy.py) HOW MANY BITS THE EXPERTS' STORED NUMBERS REALLY CARRY. Read-only on the build's files, no model
loaded. For a sample of experts: unpack the 3- or 4-bit codes of gate, up and down, measure the entropy of a code
(one table for the tensor; one table per expert; one table per row of the expert), and what general coders make of the
stored bytes (zlib 9, lzma). Scales and biases (16-bit floats) are measured the same way."""
import json, os, re, sys, zlib, lzma
import numpy as np
D = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "~/models/Qwen4-35B-A3B-MLX-mixed-3-4bit")
OUT = "/Users/you/locals/results/ssd-research"
def header(path):
    with open(path, "rb") as f:
        n = int.from_bytes(f.read(8), "little"); return json.loads(f.read(n)), 8 + n
import glob
T = {}
for p in sorted(glob.glob(D + "/model-0*.safetensors")):
    h, base = header(p)
    for k, v in h.items():
        if k != "__metadata__" and "switch_mlp" in k: T[k] = (p, v["dtype"], v["shape"], base + v["data_offsets"][0], v["data_offsets"][1] - v["data_offsets"][0])
def H(counts):
    p = counts[counts > 0] / counts.sum(); return float(-(p * np.log2(p)).sum())
def codes(raw, bits, n):
    b = np.unpackbits(raw, bitorder="little")[: n * bits].reshape(n, bits)
    return (b * (1 << np.arange(bits, dtype=np.uint8))).sum(1).astype(np.uint8)
rng = np.random.default_rng(0); res = {}
for L in (0, 7, 15, 23, 31, 39):
    for name in ("gate_proj", "up_proj", "down_proj"):
        pre = f"model.language_model.layers.{L}.mlp.switch_mlp.{name}."
        p, dt, sh, off, nb = T[pre + "weight"]; per = nb // 256
        _, sdt, ssh, soff, snb = T[pre + "scales"]; rows, groups = ssh[1], ssh[2]; cols = groups * 64
        bits = round(per * 8 / (rows * cols)); tot = np.zeros(1 << bits); hx = []; hr = []; zl = []; lz = []; sz = []
        fd = os.open(p, os.O_RDONLY)
        for e in rng.choice(256, 6, replace=False):
            raw = np.frombuffer(os.pread(fd, per, off + int(e) * per), np.uint8)
            c = codes(raw, bits, rows * cols).reshape(rows, cols)
            cnt = np.bincount(c.ravel(), minlength=1 << bits); tot += cnt; hx.append(H(cnt))
            hr.append(float(np.mean([H(np.bincount(r, minlength=1 << bits)) for r in c[:: max(1, rows // 64)]])))
            zl.append(len(zlib.compress(raw.tobytes(), 9)) / per); lz.append(len(lzma.compress(raw.tobytes(), preset=6)) / per)
            fs = os.open(T[pre + "scales"][0], os.O_RDONLY); sper = snb // 256
            sraw = os.pread(fs, sper, soff + int(e) * sper) + os.pread(os.open(T[pre + "biases"][0], os.O_RDONLY), sper, T[pre + "biases"][3] + int(e) * sper)
            sz.append(len(lzma.compress(sraw, preset=6)) / len(sraw)); os.close(fs)
        os.close(fd)
        r = dict(bits=bits, shape=[rows, cols], code_bytes=per, side_bytes=2 * sper, entropy_tensor=H(tot), entropy_expert=float(np.mean(hx)), entropy_row=float(np.mean(hr)),
                 zlib=float(np.mean(zl)), lzma=float(np.mean(lz)), side_lzma=float(np.mean(sz)), hist=(tot / tot.sum()).round(4).tolist())
        res[f"{L}/{name}"] = r
        print(f"layer {L:2d} {name:9s} {bits} bits {rows}x{cols}: entropy {r['entropy_tensor']:.3f} (per expert {r['entropy_expert']:.3f}, per row {r['entropy_row']:.3f}) = {r['entropy_expert']/bits:.3f} of stored; zlib {r['zlib']:.3f} lzma {r['lzma']:.3f}; scales+biases {2*sper} B lzma {r['side_lzma']:.3f}; hist {r['hist']}", flush=True)
tb = sum(v["code_bytes"] + v["side_bytes"] for v in res.values()); te = sum(v["code_bytes"] * v["entropy_expert"] / v["bits"] + v["side_bytes"] * v["side_lzma"] for v in res.values())
print(f"whole expert, sampled layers: entropy-coded size {te/tb:.3f} of stored")
res["ratio"] = te / tb; json.dump(res, open(OUT + "/code_entropy_" + os.path.basename(D.rstrip('/')) + ".json", "w"), indent=1)
