"""ctx_probe.py SIZES [DOCS] : Locals' server on port 8399, one long document a size as the system message,
three questions each; logs the first token's time, the server's cached count, free memory and the server's stats.
Stops the server under 5% free memory (the benchmark's rule)."""
import json, re, subprocess, sys, threading, time, urllib.request

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import sets

BASE = "http://127.0.0.1:8399"
low = [100]
stop = []


def free():
    out = subprocess.run(["memory_pressure"], capture_output=True, text=True).stdout
    return int(re.search(r"free percentage: (\d+)%", out).group(1))


def swap():
    return float(subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout.split()[5][:-1])


def watch():
    s0 = swap()
    while not stop:
        f = free()
        low[0] = min(low[0], f)
        if f < 5 or (swap() - s0 >= 1024 and f < 10):
            print(f"RULE: free {f}%, swap {swap():.0f} (was {s0:.0f}): server stopped", flush=True)
            subprocess.run(["pkill", "-9", "-f", "[l]ocals.server"])
            stop.append(1)
        time.sleep(1)


def ask(model, doc, q, limit=96):
    body = {"model": model, "stream": True, "temperature": 0, "max_tokens": limit, "reasoning_effort": "none",
            "stream_options": {"include_usage": True},
            "messages": [{"role": "system", "content": doc}, {"role": "user", "content": q + sets.L_TAIL}]}
    req = urllib.request.Request(BASE + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0, first, text, usage = time.time(), None, "", {}
    with urllib.request.urlopen(req, timeout=900) as r:
        for line in r:
            if not line.startswith(b"data: ") or b"[DONE]" in line:
                continue
            j = json.loads(line[6:])
            usage = j.get("usage") or usage
            for c in j.get("choices") or []:
                d = (c.get("delta") or {}).get("content")
                if d:
                    first = first or time.time()
                    text += d
    return (first or time.time()) - t0, time.time() - t0, text, usage


def main():
    sizes = [int(x) for x in sys.argv[1].split(",")]
    docs = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    model = [m["id"] for m in json.load(urllib.request.urlopen(BASE + "/v1/models"))["data"] if "thinking" not in m["id"]][0]
    threading.Thread(target=watch, daemon=True).start()
    print(f"start: free {free()}%, swap {swap():.0f}", flush=True)
    for size in sizes:
        for d in range(docs):
            doc, qs, _ = sets.long_doc(size, d)
            for k, (q, ans) in enumerate(qs):
                if stop:
                    return
                low[0] = 100
                try:
                    first, whole, text, usage = ask(model, doc, q)
                except Exception as e:  # noqa: BLE001
                    print(f"{size} d{d} q{k}: failed: {e!r}", flush=True)
                    return
                m = re.findall(r"Answer:\s*\**\s*\$?\s*(-?[\d,]+)", text)
                right = bool(m) and int(m[-1].replace(",", "") or 0) == ans
                try:
                    st = json.load(urllib.request.urlopen(BASE + "/stats"))
                except Exception:  # noqa: BLE001
                    st = "server gone"
                print(f"{size:6d} d{d} q{k}: prompt {usage.get('prompt_tokens')} first {first:6.2f} s whole {whole:6.2f} s "
                      f"right {right} | lowest free {low[0]}% | {json.dumps(st)[:420]}", flush=True)
    stop.append(1)


main()
