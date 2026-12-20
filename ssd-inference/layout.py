import json, os, struct, glob, re, collections
D = os.path.expanduser("~/models/Qwen4-35B-A3B-MLX-mixed-3-4bit")
BY = {"F16":2,"BF16":2,"F32":4,"U32":4,"U8":1,"I8":1,"I32":4,"U16":2,"I64":8}
rows = []
for p in sorted(glob.glob(D + "/model-*.safetensors")):
    with open(p, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]; h = json.loads(f.read(n))
    h.pop("__metadata__", None)
    for k, v in h.items():
        a, b = v["data_offsets"]; rows.append((os.path.basename(p), k, v["dtype"], v["shape"], 8 + n + a, b - a))
json.dump(rows, open("layout.json", "w"))
def cat(k):
    if k.startswith("mtp."): return "draft head (mtp)"
    if "switch_mlp" in k: return "experts: " + re.search(r"(gate_proj|up_proj|down_proj)", k).group(1) + (" weight" if k.endswith(".weight") else " scales/biases")
    if "shared_expert" in k: return "shared expert"
    if ".mlp.gate" in k or "router" in k: return "router/gates"
    if "linear_attn" in k: return "gated delta net"
    if "self_attn" in k or "indexer" in k: return "attention"
    if "lm_head" in k: return "lm_head"
    if "embed_tokens" in k: return "embedding"
    if "ple" in k or "ngram" in k: return "n-gram layer (projections)"
    if "residual" in k or "hyper" in k or "hc_" in k or "inject" in k: return "hyper-connections"
    if "norm" in k: return "norms"
    return "other: " + re.sub(r"\d+", "N", k)
tot = collections.Counter(); cnt = collections.Counter()
for f, k, dt, sh, off, nb in rows: tot[cat(k)] += nb; cnt[cat(k)] += 1
for c, n in tot.most_common(): print(f"{n/1e9:8.3f} GB  {cnt[c]:5d} tensors  {c}")
print("total", sum(tot.values())/1e9)
# one layer's expert tensors
print()
for f, k, dt, sh, off, nb in rows:
    if ".layers.5." in k and ("switch_mlp" in k or "shared" in k or "mlp.gate" in k or "router" in k): print(f, k, dt, sh, off, nb)
print()
ks = [k for f,k,*_ in rows if ".layers.5." in k]; print(len(ks)); print("\n".join(ks))
