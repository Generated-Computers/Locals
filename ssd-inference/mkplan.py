import json, os, random, re, sys
D = os.path.expanduser("~/models/Qwen4-35B-A3B-MLX-mixed-3-4bit")
rows = json.load(open("layout.json")); random.seed(int(sys.argv[2])); kind = sys.argv[1]; R = int(sys.argv[3])
files = sorted({r[0] for r in rows}); fi = {f: i for i, f in enumerate(files)}
ex = {}
for f, k, dt, sh, off, nb in rows:
    m = re.match(r"model\.language_model\.layers\.(\d+)\.mlp\.switch_mlp\.", k)
    if m: ex.setdefault(int(m.group(1)), []).append((fi[f], off, nb // 256))
out = [str(len(files) + 1)] + [f"{D}/{f}" for f in files] + [f"{D}/ngram.i8"]
NG = len(files); per = sum(s for _, _, s in ex[5])
for r in range(R):
    L = random.randrange(40); es = random.sample(range(256), 8)
    if kind == "built8":     # one layer's 8 experts as the build stores them: 72 ranges
        for e in es:
            for f, off, s in ex[L]: out.append(f"{r} {f} {off + e * s} {s}")
    elif kind == "built1":   # one missing expert: 9 ranges
        for f, off, s in ex[L]: out.append(f"{r} {f} {off + es[0] * s} {s}")
    elif kind == "rec8":     # 8 experts, each one contiguous record (stand-in file)
        for e in es: out.append(f"{r} {NG} {random.randrange(0, 20_000_000_000 // 16384) * 16384} {per}")
    elif kind == "rec1":
        out.append(f"{r} {NG} {random.randrange(0, 20_000_000_000 // 16384) * 16384} {per}")
    elif kind == "bundle8":  # the 8 experts adjacent on disk: one read
        out.append(f"{r} {NG} {random.randrange(0, 20_000_000_000 // 16384) * 16384} {8 * per}")
print("\n".join(out))
