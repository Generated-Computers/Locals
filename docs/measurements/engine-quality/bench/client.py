"""One client for every engine: the three fixed sets sent to an OpenAI-compatible server, timed on the client's
clock, tokens counted by the client with the model's own tokenizer. Nothing a server reports is trusted.

    python client.py fid   --base http://127.0.0.1:8399/v1 --model ID --prompts rendered.json --tokenizer tokenizer.json --out x.json
    python client.py task  --base ... --model ID --tokenizer ... --out x.json [--at-once 4]
    python client.py speed --base ... --model ID --tokenizer ... --out x.json [--sizes 1,4]

--extra '{"k": v}' is merged into every request body (what an engine needs to turn thinking off, for example).
--chat-extra / --text-extra are merged into chat or text-completion bodies only.
"""
import argparse
import http.client
import json
import re
import statistics
import threading
import time
import urllib.parse

import sets


def stream(base, path, body, rec, start=None, timeout=3600):
    """POST a streamed request; record send, first-piece and last-piece times, text, finish reason and usage."""
    u = urllib.parse.urlsplit(base)
    conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=timeout)
    if start is not None:
        start.wait()
    rec["t_send"] = time.perf_counter()
    text, think, usage, finish = [], [], None, None
    try:
        conn.request("POST", u.path.rstrip("/") + path, json.dumps(body), {"Content-Type": "application/json"})
        r = conn.getresponse()
        if r.status != 200:
            rec["error"] = f"HTTP {r.status}: {r.read()[:400].decode(errors='replace')}"
            return
        for raw in r:
            line = raw.decode(errors="replace").strip()
            if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                continue
            d = json.loads(line[5:])
            usage = d.get("usage") or usage
            for c in d.get("choices") or []:
                delta = c.get("delta") or {}
                piece = c.get("text") or delta.get("content") or ""
                th = delta.get("reasoning_content") or delta.get("reasoning") or ""
                if piece or th:
                    now = time.perf_counter()
                    rec.setdefault("t_first", now)
                    rec["t_last"] = now
                    text.append(piece)
                    think.append(th)
                finish = c.get("finish_reason") or finish
    except Exception as e:  # noqa: BLE001
        rec["error"] = f"{type(e).__name__}: {e}"
    finally:
        rec["t_end"] = time.perf_counter()
        conn.close()
        rec.update(text="".join(text), thinking="".join(think), usage=usage, finish=finish)


def together(base, path, bodies):
    recs = [{} for _ in bodies]
    start = threading.Event()
    ths = [threading.Thread(target=stream, args=(base, path, b, r, start), daemon=True) for b, r in zip(bodies, recs)]
    for t in ths:
        t.start()
    start.set()
    for t in ths:
        t.join()
    return recs


def count(tok, rec):
    rec["tokens"] = tok.encode(rec.get("text", "") + rec.get("thinking", ""), add_special_tokens=False).ids
    rec["n"] = len(rec["tokens"])
    rec["n_server"] = (rec.get("usage") or {}).get("completion_tokens")


def chat_body(a, content, max_tokens):
    body = {"model": a.model, "messages": [{"role": "user", "content": content}], "max_tokens": max_tokens,
            "temperature": 0, "seed": 0, "stream": True, "stream_options": {"include_usage": True}, **a.extra, **a.chat_extra}
    if a.no_sampling_fields:
        body.pop("temperature"), body.pop("seed")
    return body


def fid(a, tok):
    """Set F as raw text prompts (the model's own template, rendered once for every engine), one at a time."""
    rendered = json.load(open(a.prompts))
    out = []
    for i, (kind, _q) in enumerate(sets.F):
        body = {"model": a.model, "prompt": rendered["F"][i], "max_tokens": sets.F_MAX_TOKENS, "temperature": 0,
                "seed": 0, "stream": True, "stream_options": {"include_usage": True}, **a.extra, **a.text_extra}
        rec = {"i": i, "kind": kind}
        if a.fid_via_chat:  # a server with no text endpoint: the question as a chat message; the prompt token count is
            # checked below against the template's, and the reply must come without a thought
            body = chat_body(a, _q, sets.F_MAX_TOKENS)
            stream(a.base, "/chat/completions", body, rec)
        else:
            stream(a.base, "/completions", body, rec)
        if "error" not in rec and "t_first" not in rec:
            rec["error"] = "the stream ended with no text (finish %r)" % (rec.get("finish"),)
        if "error" in rec:
            print(f"fid {i}: {rec['error']}", flush=True)
            return {"replies": out, "stopped": f"at prompt {i}: {rec['error']}"}
        count(tok, rec)
        rec["prompt_tokens"] = (rec.get("usage") or {}).get("prompt_tokens")
        if rec["prompt_tokens"] not in (None, len(rendered["F_ids"][i])):
            print(f"  !! the server read {rec['prompt_tokens']} prompt tokens, the template gives {len(rendered['F_ids'][i])}")
        dt = rec["t_last"] - rec["t_first"] if rec["n"] > 1 else 0
        print(f"F{i:02d} {kind:6s} {rec['n']:4d} tok (server {rec['n_server']}) finish {rec['finish']}, first "
              f"{rec['t_first'] - rec['t_send']:.2f} s, {(rec['n'] - 1) / dt if dt else 0:6.1f} tok/s | "
              f"{rec['text'][:70]!r}", flush=True)
        out.append(rec)
    return {"replies": out}


def task(a, tok):
    """Set T through the chat endpoint (the engine's own template), a few at once; the last 'Answer: N' is checked."""
    ts = sets.tasks()
    t0 = time.perf_counter()
    recs, stopped = [], None
    for k in range(0, len(ts), a.at_once):
        part = ts[k:k + a.at_once]
        got = together(a.base, "/chat/completions", [chat_body(a, t["q"], sets.T_MAX_TOKENS) for t in part])
        bad = [r["error"] for r in got if "error" in r]
        if bad:
            print(f"task {part[0]['i']}: {bad[0]}", flush=True)
            stopped = f"at item {part[0]['i']}: {bad[0]}"
            break
        for t, r in zip(part, got):
            count(tok, r)
            m = re.findall(r"Answer:\s*\**\s*\$?\s*(-?[\d,]+)", r["text"])
            r.update(i=t["i"], family=t["family"], answer=t["answer"],
                     right=bool(m) and int(m[-1].replace(",", "") or 0) == t["answer"], answered=bool(m))
            recs.append(r)
        print(f"T {k + len(part):3d}/{len(ts)}: {sum(r['right'] for r in recs)} right, "
              f"{sum(not r['answered'] for r in recs)} without an answer line", flush=True)
    took = time.perf_counter() - t0
    fam = {f: [sum(r["right"] for r in recs if r["family"] == f), sum(r["family"] == f for r in recs)]
           for f in ("word", "trace", "reason")}
    print(f"T: {sum(r['right'] for r in recs)} of {len(recs)} right in {took:.0f} s; by family {fam}")
    return {"right": sum(r["right"] for r in recs), "n": len(recs), "by_family": fam, "s": took, "at_once": a.at_once,
            "replies": recs, **({"stopped": stopped} if stopped else {})}


def speed(a, tok):
    """Set S: n requests at once, every reply to the token limit, two rounds a size after one warm-up."""
    together(a.base, "/chat/completions", [chat_body(a, sets.speed_prompt(0, 0, 99), 32)])
    results = []
    for size in [int(x) for x in a.sizes.split(",")]:
        rounds = []
        for rnd in range(a.rounds):
            recs = together(a.base, "/chat/completions",
                            [chat_body(a, sets.speed_prompt(size, i, rnd, a.speed_tokens), a.speed_tokens) for i in range(size)])
            err = [r["error"] for r in recs if "error" in r]
            if err:
                print(f"speed {size}: {err[0]}", flush=True)
                return {"results": results, "stopped": f"at {size} at once: {err[0]}"}
            for r in recs:
                count(tok, r)
            t0 = min(r["t_send"] for r in recs)
            seen = [r for r in recs if "t_first" in r]  # (a server that hides a reply's thought may show nothing of it)
            first = min(r["t_first"] for r in seen) if seen else None
            last = max(r["t_last"] for r in seen) if seen else None
            end = max(r["t_end"] for r in recs)
            n = sum(r["n"] for r in recs)
            claimed = sum(r["n_server"] or 0 for r in recs)
            res = {"size": size, "round": rnd, "tokens": n, "e2e_s": end - t0, "e2e_tps": n / (end - t0),
                   # what the server says it wrote (hidden tokens too) on the client's clock, send to end of stream
                   "claimed_tokens": claimed, "claimed_e2e_tps": claimed / (end - t0),
                   "decode_tps": (n - len(seen)) / (last - first) if seen and last > first else 0.0,
                   "ttft_median_s": statistics.median(r["t_first"] - r["t_send"] for r in seen) if seen else None,
                   "ttft_max_s": max(r["t_first"] - r["t_send"] for r in seen) if seen else None,
                   "server_tokens": [r["n_server"] for r in recs], "finish": [r["finish"] for r in recs],
                   "thinking_chars": sum(len(r["thinking"]) for r in recs),
                   "replies": [{"text": r["text"], "n": r["n"]} for r in recs]}
            rounds.append(res)
            print(f"S {size} at once, round {rnd}: decode {res['decode_tps']:6.1f} tok/s, end to end "
                  f"{res['e2e_tps']:6.1f} ({n} tokens in {res['e2e_s']:.1f} s), first token {res['ttft_median_s']:.2f} s; "
                  f"finish {sorted(set(res['finish']), key=str)}; server counted {sum(x or 0 for x in res['server_tokens'])} | "
                  f"{recs[0]['text'][:60]!r}", flush=True)
        results.append({"size": size, "rounds": rounds,
                        "decode_tps": statistics.median(r["decode_tps"] for r in rounds),
                        "e2e_tps": statistics.median(r["e2e_tps"] for r in rounds),
                        "claimed_e2e_tps": statistics.median(r["claimed_e2e_tps"] for r in rounds),
                        "ttft_median_s": statistics.median(r["ttft_median_s"] or 0 for r in rounds)})
    return {"results": results}


def long(a, tok):
    """Set L: for each document, the first question cold (the time to its first token is the reading), two more
    on the same document (a server that keeps the prompt reads only the question), then a summary (writing)."""
    sizes = [int(x) for x in a.long_sizes.split(",")] if a.long_sizes else list(sets.L_SIZES)
    recs, stopped = [], None
    for size in sizes:
        for d in range(sets.L_DOCS):
            doc, qs, summ = sets.long_doc(size, d)
            n_doc = len(tok.encode(doc, add_special_tokens=False).ids)
            asks = [(q + sets.L_TAIL, ans, sets.L_MAX_TOKENS) for q, ans in qs] + [(summ, None, sets.L_SUMMARY_TOKENS)]
            for k, (q, ans, limit) in enumerate(asks):
                r = {"size": size, "d": d, "k": k, "doc_tokens": n_doc}
                body = chat_body(a, q, limit)  # the document is the system message: what stays the same between questions
                body["messages"] = [{"role": "system", "content": doc}] + body["messages"]
                stream(a.base, "/chat/completions", body, r)
                if "error" not in r and "t_first" not in r:
                    r["error"] = "the stream ended with no text (finish %r)" % (r.get("finish"),)
                if "error" in r:
                    stopped = f"at {size} tokens, document {d}, question {k}: {r['error']}"
                    break
                count(tok, r)
                r["prompt_tokens"] = (r.get("usage") or {}).get("prompt_tokens")
                r["first_s"], r["all_s"] = r["t_first"] - r["t_send"], r["t_end"] - r["t_send"]
                if ans is not None:
                    m = re.findall(r"Answer:\s*\**\s*\$?\s*(-?[\d,]+)", r["text"])
                    r.update(answer=ans, answered=bool(m), right=bool(m) and int(m[-1].replace(",", "") or 0) == ans)
                else:
                    dt = r["t_last"] - r["t_first"]
                    r["write_tps"] = ((r["n_server"] or r["n"]) - 1) / dt if dt > 0 else 0.0
                recs.append(r)
                print(f"L {size:6d} d{d} q{k}: doc {n_doc} tok, first token {r['first_s']:7.2f} s, whole {r['all_s']:7.2f} s"
                      + (f", right {r['right']}" if ans is not None else f", writes {r['write_tps']:.1f} tok/s")
                      + f" | {r['text'][-60:]!r}", flush=True)
            if stopped:
                break
        if stopped:
            print("long:", stopped, flush=True)
            break
    by = []
    for size in sizes:
        mine = [r for r in recs if r["size"] == size]
        cold = [r for r in mine if r["k"] == 0]
        warm = [r for r in mine if r["k"] in (1, 2)]
        qa = [r for r in mine if r["k"] < 3]
        wr = [r for r in mine if r["k"] == 3]
        if not cold:
            continue
        by.append({"size": size, "doc_tokens": statistics.median(r["doc_tokens"] for r in cold),
                   "cold_first_s": statistics.median(r["first_s"] for r in cold),
                   "read_tps": statistics.median(r["doc_tokens"] / r["first_s"] for r in cold),
                   "warm_first_s": statistics.median(r["first_s"] for r in warm) if warm else None,
                   "right": sum(r["right"] for r in qa), "n": len(qa),
                   "write_tps": statistics.median(r["write_tps"] for r in wr) if wr else None})
        print(by[-1], flush=True)
    return {"by_size": by, "right": sum(r.get("right", False) for r in recs), "n": sum("right" in r for r in recs),
            "replies": [{k: v for k, v in r.items() if k != "tokens"} for r in recs], **({"stopped": stopped} if stopped else {})}


def tools(a, tok):
    """Set C: one request at a time with four tools offered (not streamed); the call's name and arguments are checked."""
    import urllib.request
    recs, stopped = [], None
    for i, t in enumerate(sets.calls()):
        body = {"model": a.model, "messages": [{"role": "user", "content": t["q"]}], "tools": sets.C_TOOLS, "max_tokens": 256,
                "temperature": 0, "seed": 0, **a.extra, **a.chat_extra}
        r = {"i": i, "want": {"name": t["name"], "args": t["args"]}}
        t0 = time.perf_counter()
        try:
            req = urllib.request.Request(a.base + "/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
            d = json.load(urllib.request.urlopen(req, timeout=600))
        except Exception as e:  # noqa: BLE001
            stopped = f"at call {i}: {type(e).__name__}: {e}"
            break
        r["s"] = time.perf_counter() - t0
        msg = d["choices"][0]["message"]
        tc = (msg.get("tool_calls") or [{}])[0].get("function") or {}
        r["name"], r["raw"], r["text"] = tc.get("name"), tc.get("arguments"), msg.get("content")
        r["n_server"] = (d.get("usage") or {}).get("completion_tokens")
        try:
            got = json.loads(tc.get("arguments") or "{}") if isinstance(tc.get("arguments"), str) else (tc.get("arguments") or {})
        except ValueError:
            got = None
        r["valid"] = isinstance(got, dict) and bool(tc.get("name"))

        def same(x, y):
            if isinstance(y, (int, float)):
                try:
                    return float(x) == float(y)
                except (TypeError, ValueError):
                    return False
            return str(x).strip().lower() == str(y).lower()

        r["right"] = bool(r["valid"] and tc.get("name") == t["name"] and set(got) == set(t["args"])
                          and all(same(got[k], v) for k, v in t["args"].items()))
        recs.append(r)
        print(f"C{i:02d} {r['s']:5.2f} s right {r['right']} | {r['name']} {r['raw']!r:.90} | {(r['text'] or '')[:40]!r}", flush=True)
    if stopped:
        print("tools:", stopped, flush=True)
    print(f"C: {sum(r['right'] for r in recs)} of {len(recs)} right, {sum(r['valid'] for r in recs)} valid calls, "
          f"median {statistics.median(r['s'] for r in recs) if recs else 0:.2f} s a call", flush=True)
    return {"right": sum(r["right"] for r in recs), "valid": sum(r["valid"] for r in recs), "n": len(recs),
            "median_s": statistics.median(r["s"] for r in recs) if recs else None, "replies": recs, **({"stopped": stopped} if stopped else {})}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["fid", "task", "speed", "long", "tools"])
    ap.add_argument("--base", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokenizer", required=True, help="the model's tokenizer.json (the client's token counts)")
    ap.add_argument("--prompts", help="rendered prompts (render.py), for fid")
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--extra", type=json.loads, default={})
    ap.add_argument("--chat-extra", type=json.loads, default={})
    ap.add_argument("--text-extra", type=json.loads, default={})
    ap.add_argument("--at-once", type=int, default=4)
    ap.add_argument("--sizes", default="1,4")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--long-sizes", default="")
    ap.add_argument("--speed-tokens", type=int, default=sets.S_MAX_TOKENS, help="reply length of set S (18 December: 2048)")
    ap.add_argument("--fid-via-chat", action="store_true")
    ap.add_argument("--no-sampling-fields", action="store_true", help="leave temperature and seed out (a server that refuses them)")
    a = ap.parse_args()
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(a.tokenizer)
    res = {"fid": fid, "task": task, "speed": speed, "long": long, "tools": tools}[a.mode](a, tok)
    res.update(mode=a.mode, label=a.label, base=a.base, model=a.model, extra=a.extra, chat_extra=a.chat_extra,
               text_extra=a.text_extra, when=time.strftime("%Y-%m-%d %H:%M:%S"))
    with open(a.out, "w") as f:
        json.dump(res, f)
    if res.get("stopped"):
        raise SystemExit("stopped " + res["stopped"])


if __name__ == "__main__":
    main()
