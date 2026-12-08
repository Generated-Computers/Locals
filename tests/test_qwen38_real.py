"""Qwen 3.8 on real weights, the model this Mac holds, through the server as a user runs it.

Opt-in (a model of 16 GB or more on the GPU, minutes a model):

    LOCALS_QWEN38_REAL=1 python -m pytest tests/test_qwen38_real.py -v

"qwen3.8" is Qwen3.8-Flash-Next's build on a Mac with 128 GB of memory or more and Qwen3.8-27B at 4 bits on a smaller
one (defaults.qwen38), so this file tests the large model where there is one and the small one elsewhere. The 27B is
another architecture (Qwen3.5's), though: what stands for Flash-Next on a Mac that cannot hold it is Qwen4-35B-A3B's
build, the same code at other sizes (models/qwen4_moe.py), which is the second model here where its folder is there
(LOCALS_QWEN4_BUILD, default ~/models/Qwen4-35B-A3B-MLX-mixed-3-4bit).

Nothing is downloaded or converted: a model that is not on the Mac is skipped, and so is one the memory free at that
moment does not hold. One server at a time, a process of its own, stopped when its tests end or when the Mac's free
memory falls under LOCALS_QWEN38_REAL_FLOOR percent (default 6) or its swap grows by LOCALS_QWEN38_REAL_SWAP_MB (default
2000) once the model is loaded; three times that is let pass while it loads (a model that takes most of the memory
moves the other apps' out, once: 2.5 GB for the 27B on a 24 GB Mac). The two tests that need room, four requests
at once and a prompt of 5,250 tokens, are skipped where the Mac has under 6 GB left with the model loaded: single
short requests are what such a Mac is asked. The questions have one right answer each: a model whose weights were converted wrongly fails them, where a server test on random weights
passes. LOCALS_QWEN38_REAL_REPORT names a file for the speeds seen.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

REAL = os.environ.get("LOCALS_QWEN38_REAL") == "1"
PORT = int(os.environ.get("LOCALS_QWEN38_REAL_PORT", "8397"))
URL = f"http://127.0.0.1:{PORT}"
FLOOR = int(os.environ.get("LOCALS_QWEN38_REAL_FLOOR", "6"))
SWAP_MB = int(os.environ.get("LOCALS_QWEN38_REAL_SWAP_MB", "2000"))
QWEN4 = os.environ.get("LOCALS_QWEN4_BUILD", "~/models/Qwen4-35B-A3B-MLX-mixed-3-4bit")
pytestmark = [pytest.mark.skipif(not REAL, reason="real weights: set LOCALS_QWEN38_REAL=1"), pytest.mark.model]


def _free_percent() -> int:
    out = subprocess.run(["memory_pressure"], capture_output=True, text=True).stdout
    m = re.search(r"free percentage: (\d+)%", out)
    return int(m[1]) if m else 100


def _swap_mb() -> float:
    out = subprocess.run(["/usr/sbin/sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    m = re.search(r"used = ([0-9.]+)M", out)
    return float(m[1]) if m else 0.0


def _where(name: str):
    """(the model as the server takes it, why it is skipped or None)."""
    import locals.defaults as d

    if name == "qwen4":
        path = Path(QWEN4).expanduser()
        return str(path), None if (path / "config.json").exists() else f"no build in {path}"
    model = d.model_id("qwen3.8")
    if d.is_flash_build(model):
        return model, None if d.flash_ready(model) else f"Qwen3.8-Flash-Next's build is not made ({model}): locals start --model qwen3.8 makes it"
    return model, None if d.cached_snapshot(model, ["*.json", "*.safetensors"]) is not None else f"{model} is not downloaded"


class Running:
    def __init__(self, name: str, model: str, proc, log: Path):
        self.name, self.model, self.proc, self.log = name, model, proc, log
        self.stopped, self.speeds, self.low = None, [], 100
        self.swap0, self.loaded, self.load_swap_mb = _swap_mb(), False, 0.0

    def post(self, path: str, body: dict, stream: bool = False):
        if self.stopped:
            pytest.fail(self.stopped)
        req = urllib.request.Request(URL + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=900) as r:
                if not stream:
                    return json.loads(r.read())
                return [json.loads(line[6:]) for line in r if line.startswith(b"data: ") and b"[DONE]" not in line]
        except urllib.error.HTTPError as e:
            pytest.fail(f"{path}: HTTP {e.code}: {e.read().decode()[:500]}")
        except Exception as e:  # noqa: BLE001
            pytest.fail(self.stopped or f"{path}: {e!r}; the server's log: {self.log}")

    def chat(self, content, max_tokens: int = 64, think: bool = False, **kw) -> dict:
        msgs = content if isinstance(content, list) else [{"role": "user", "content": content}]
        body = {"model": "locals", "messages": msgs, "max_tokens": max_tokens, "temperature": 0, **kw}
        body.update({"reasoning_effort": "medium", "chat_template_kwargs": {"enable_thinking": True}} if think
                    else {"reasoning_effort": "none"})
        t = time.time()
        r = self.post("/v1/chat/completions", body)
        assert "choices" in r, r
        u = r.get("usage") or {}
        if u.get("completion_tokens", 0) >= 16:
            self.speeds.append(round(u["completion_tokens"] / max(time.time() - t, 1e-3), 1))
        return r


def _text(r: dict) -> str:
    return r["choices"][0]["message"].get("content") or ""


@pytest.fixture(scope="module", params=["qwen3.8", "qwen4"])
def srv(request, tmp_path_factory):
    import locals.defaults as d

    model, why = _where(request.param)
    if why:
        pytest.skip(why)
    big = d.too_big(model)
    if big:
        pytest.skip(big)
    w = d.weights_gb(model) or 0.0
    free = _free_percent() / 100 * d.memory_gb()
    if w + 3.0 > free:  # (a model that would load into swap: the Mac it ran on first stopped once)
        pytest.skip(f"{model} has {w:.1f} GB of weights and {free:.1f} GB of memory are free now: quit large apps")
    log = tmp_path_factory.mktemp("real") / f"{request.param}.log"
    # (no kernel timing between the requests: it is not what is tested, and it takes memory the model's Mac may not have)
    env = dict(os.environ, HF_HUB_OFFLINE="1", LOCALS_TUNE=os.environ.get("LOCALS_TUNE", "off"))
    with open(log, "w") as f:
        proc = subprocess.Popen([sys.executable, "-m", "locals.server", "--model", model, "--port", str(PORT), "--cache-gb", "1",
                                 "--slots", "4", "--temp", "0"], stdout=f, stderr=subprocess.STDOUT, env=env)
    run = Running(request.param, model, proc, log)

    def watch():
        while proc.poll() is None:
            free_now, grown = _free_percent(), _swap_mb() - run.swap0
            run.low = min(run.low, free_now)
            if free_now < FLOOR or grown > (SWAP_MB if run.loaded else 3 * SWAP_MB):
                run.stopped = f"stopped {model}: the Mac's memory was {free_now}% free and its swap had grown {grown:.0f} MB"
                proc.terminate()
                return
            time.sleep(2)

    threading.Thread(target=watch, daemon=True).start()
    try:
        t0 = time.time()
        while True:
            if proc.poll() is not None:
                pytest.fail(run.stopped or f"the server ended while loading {model}:\n" + log.read_text()[-2000:])
            try:
                urllib.request.urlopen(URL + "/v1/models", timeout=2).read()
                break
            except Exception:  # noqa: BLE001
                if time.time() - t0 > 1800:
                    pytest.fail(f"{model} was not loaded after 30 minutes; the server's log: {log}")
                time.sleep(1)
        run.load_s = round(time.time() - t0, 1)
        run.load_swap_mb, run.swap0, run.loaded = round(_swap_mb() - run.swap0), _swap_mb(), True
        run.room_gb = _free_percent() / 100 * d.memory_gb()  # what the Mac has left with the model loaded
        yield run
    finally:
        proc.terminate()
        try:
            proc.wait(60)
        except subprocess.TimeoutExpired:
            proc.kill()
        report = {"name": run.name, "model": model, "weights_gb": round(w, 1), "load_s": getattr(run, "load_s", None),
                  "tokens_per_s": sorted(run.speeds), "room_gb": round(getattr(run, "room_gb", 0), 1), "lowest_free_percent": run.low, "swap_grown_loading_mb": run.load_swap_mb,
                  "swap_grown_after_mb": round(_swap_mb() - run.swap0), "stopped": run.stopped,
                  "tracebacks": log.read_text().count("Traceback")}
        print("\n" + json.dumps(report), flush=True)
        if os.environ.get("LOCALS_QWEN38_REAL_REPORT"):
            with open(os.environ["LOCALS_QWEN38_REAL_REPORT"], "a") as f:
                f.write(json.dumps(report) + "\n")
        time.sleep(3)  # (the memory is given back before the next model loads)


def test_text_goes_on_as_it_should(srv):
    r = srv.post("/v1/completions", {"model": "locals", "prompt": "The capital of France is", "max_tokens": 8, "temperature": 0})
    assert "Paris" in r["choices"][0]["text"], r


def test_an_answer_without_thinking(srv):
    r = srv.chat("What is 17 + 25? Reply with only the number.", max_tokens=16)
    msg = r["choices"][0]["message"]
    assert re.sub(r"\D", "", _text(r)) == "42" and not (msg.get("reasoning_content") or msg.get("reasoning")), r
    assert r["choices"][0]["finish_reason"] == "stop"


def test_thinking_then_the_answer(srv):
    r = srv.chat("A train leaves at 9:40 and arrives at 11:15 the same morning. How many minutes is the trip? "
                 "End with only the number.", max_tokens=1500, think=True)
    msg = r["choices"][0]["message"]
    assert (msg.get("reasoning_content") or msg.get("reasoning") or "").strip(), r
    assert "95" in _text(r) and "<think>" not in _text(r), r


TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "The weather in a city now.", "parameters": {
    "type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["C", "F"]}}, "required": ["city"]}}}]


def test_a_tool_is_called_and_its_result_used(srv):
    msgs = [{"role": "user", "content": "What is the weather in Lisbon right now, in Celsius?"}]
    r = srv.chat(msgs, max_tokens=200, tools=TOOLS)
    msg = r["choices"][0]["message"]
    assert r["choices"][0]["finish_reason"] == "tool_calls" and len(msg["tool_calls"]) == 1, r
    call = msg["tool_calls"][0]
    args = json.loads(call["function"]["arguments"])
    assert call["function"]["name"] == "get_weather" and "lisbon" in args["city"].lower(), r
    msgs += [msg, {"role": "tool", "tool_call_id": call["id"], "content": json.dumps({"temperature": 23, "unit": "C", "sky": "overcast"})}]
    r2 = srv.chat(msgs, max_tokens=120, tools=TOOLS)
    assert "23" in _text(r2) and not r2["choices"][0]["message"].get("tool_calls"), r2
    assert r2["usage"]["prompt_tokens_details"]["cached_tokens"] > 0  # the first turn is not read again


def test_an_answer_in_the_json_asked_for(srv):
    schema = {"type": "object", "properties": {"country": {"type": "string"}, "population_millions": {"type": "number"}},
              "required": ["country", "population_millions"], "additionalProperties": False}
    r = srv.chat("Which country is Tokyo the capital of, and about how many million people live in that country?", max_tokens=80,
                 response_format={"type": "json_schema", "json_schema": {"name": "answer", "schema": schema}})
    got = json.loads(_text(r))
    assert got["country"].strip().lower() == "japan" and 100 <= got["population_millions"] <= 140, got


def test_a_stream_is_the_reply(srv):
    body = {"model": "locals", "max_tokens": 60, "temperature": 0, "reasoning_effort": "none",
            "messages": [{"role": "user", "content": "Name the four seasons of the year, one a line, nothing else."}]}
    whole = _text(srv.post("/v1/chat/completions", body))
    parts = srv.post("/v1/chat/completions", dict(body, stream=True), stream=True)
    streamed = "".join((c.get("delta") or {}).get("content") or "" for p in parts for c in p.get("choices", []))
    assert streamed == whole and all(s in whole.lower() for s in ("spring", "summer", "winter")), (whole, streamed)


def test_four_requests_at_once(srv):
    # (on a 24 GB Mac with other apps open, Qwen4-35B-A3B's build has 2 to 4 GB left once loaded and the 27B under 5:
    # four at once took either to 4 or 5% of the Mac's memory free, where the server is stopped)
    if srv.room_gb < 6:
        pytest.skip(f"the Mac has {srv.room_gb:.1f} GB of memory left beside the model: no room for four requests at once")
    sums = [(123, 456), (17, 99), (2048, 512), (71, 29)]
    got = [None] * len(sums)

    def ask(i, a, b):
        got[i] = _text(srv.chat(f"What is {a} + {b}? Reply with only the number.", max_tokens=16))

    threads = [threading.Thread(target=ask, args=(i, a, b)) for i, (a, b) in enumerate(sums)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert [re.sub(r"\D", "", g or "") for g in got] == [str(a + b) for a, b in sums], got


def test_code_it_writes_runs(srv, tmp_path):
    r = srv.chat("Write a Python function collatz_steps(n) that returns how many steps the Collatz rule (halve an even "
                 "number, 3n + 1 for an odd one) takes to reach 1 from n. Reply with one python code block and nothing else.",
                 max_tokens=400)
    m = re.search(r"```(?:python)?\n(.*?)```", _text(r), re.S)
    assert m, _text(r)
    (tmp_path / "answer.py").write_text(m[1] + "\nassert collatz_steps(1) == 0 and collatz_steps(6) == 8 and collatz_steps(27) == 111\n")
    p = subprocess.run([sys.executable, "-I", "answer.py"], cwd=tmp_path, capture_output=True, text=True, timeout=30)
    assert p.returncode == 0, (m[1], p.stderr[-500:])


def test_a_long_prompt_is_read_and_kept(srv):
    # (5,250 tokens. The 27B on a 24 GB Mac with other apps open has 4.6 GB left once loaded, and went to 3% of the
    # Mac's memory free reading them, and to 4% reading a quarter of them)
    if srv.room_gb < 6:
        pytest.skip(f"the Mac has {srv.room_gb:.1f} GB of memory left beside the model: no room to read a long prompt")
    rows = 220
    lines = [f"Entry {i}: shelf {(i * 37) % 90 + 10}, crate {(i * 53) % 900 + 100}, checked by clerk {(i * 7) % 12 + 1}." for i in range(1, rows + 1)]
    lines[36] = "Entry 37: shelf 64, crate 518, checked by clerk 9. The code word for this audit is marmalade-73."
    doc = "The warehouse ledger:\n" + "\n".join(lines)
    first = [{"role": "user", "content": doc + "\n\nWhat is the code word for this audit? Reply with only the code word."}]
    r = srv.chat(first, max_tokens=24)
    assert "marmalade-73" in _text(r).lower(), r
    assert r["usage"]["prompt_tokens"] > 20 * rows
    again = first + [r["choices"][0]["message"], {"role": "user", "content": "Which crate does entry 37 name? Reply with only the number."}]
    r2 = srv.chat(again, max_tokens=24)
    assert "518" in _text(r2), r2
    assert r2["usage"]["prompt_tokens_details"]["cached_tokens"] >= r["usage"]["prompt_tokens"] - 16, r2["usage"]


def test_nothing_went_wrong_in_the_server(srv):
    """(last: the server's own account of the requests above)"""
    assert srv.stopped is None and srv.proc.poll() is None
    assert "Traceback" not in srv.log.read_text()
