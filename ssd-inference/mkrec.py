"""(mkrec.py) A real one-record-per-expert file for a few layers (under 1 GB), to time real records against the build's
9 ranges. Record = the expert's 9 slices one after another, padded to whole 16 KB pages. usage: mkrec.py out layer [layer ...]"""
import json, os, re, sys
D = os.path.expanduser("~/models/Qwen4-35B-A3B-MLX-mixed-3-4bit"); out = sys.argv[1]; LAYERS = [int(v) for v in sys.argv[2:]]
rows = json.load(open("/Users/you/locals/results/ssd-research/layout.json")); ex = {}
for f, k, dt, sh, off, nb in rows:
    m = re.match(r"model\.language_model\.layers\.(\d+)\.mlp\.switch_mlp\.", k)
    if m: ex.setdefault(int(m.group(1)), []).append((f, off, nb // 256))
fds = {}; index = {}; pos = 0
with open(out, "wb") as w:
    for L in LAYERS:
        per = sum(s for _, _, s in ex[L]); rec = (per + 16383) // 16384 * 16384
        for e in range(256):
            buf = b"".join(os.pread(fds.setdefault(f, os.open(D + "/" + f, os.O_RDONLY)), s, off + e * s) for f, off, s in ex[L])
            w.write(buf + b"\0" * (rec - per)); index[f"{L}/{e}"] = (pos, rec); pos += rec
json.dump(dict(index=index, layers=LAYERS, ranges={L: [(f, off, s) for f, off, s in ex[L]] for L in LAYERS}), open(out + ".json", "w"))
print("wrote", pos / 1e6, "MB")
