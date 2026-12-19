"""Muse Glimmer 1.5 on real weights, both builds, through the server as a user runs it.

Opt-in (15.7 GB of weights on the GPU, minutes a build):

    LOCALS_MUSE_REAL=1 python -m pytest tests/test_muse_real.py -v

Nothing is downloaded or converted: a build that is not on the Mac is skipped (``locals start --model muse-glimmer``
and ``--model muse-glimmer-uncensored`` make them), and so is one the memory free at that moment does not hold. One
server at a time, a process of its own, stopped when its tests end or when the Mac's free memory falls under
LOCALS_MUSE_REAL_FLOOR percent (default 6) or its swap grows by LOCALS_MUSE_REAL_SWAP_MB (default 2000) once the model
is loaded; three times that is let pass while it loads. The questions have one right answer each: a model whose
weights were converted wrongly, or whose logits the engine scales wrongly, fails them, where a server test on random
weights passes. LOCALS_MUSE_REAL_REPORT names a file for the speeds seen.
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

REAL = os.environ.get("LOCALS_MUSE_REAL") == "1"
PORT = int(os.environ.get("LOCALS_MUSE_REAL_PORT", "8396"))
URL = f"http://127.0.0.1:{PORT}"
FLOOR = int(os.environ.get("LOCALS_MUSE_REAL_FLOOR", "6"))
SWAP_MB = int(os.environ.get("LOCALS_MUSE_REAL_SWAP_MB", "2000"))
pytestmark = [pytest.mark.skipif(not REAL, reason="real weights: set LOCALS_MUSE_REAL=1"), pytest.mark.model]


def _free_percent() -> int:
    out = subprocess.run(["memory_pressure"], capture_output=True, text=True).stdout
    m = re.search(r"free percentage: (\d+)%", out)
    return int(m[1]) if m else 100


def _swap_mb() -> float:
    out = subprocess.run(["/usr/sbin/sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    m = re.search(r"used = ([0-9.]+)M", out)
    return float(m[1]) if m else 0.0


class Running:
    def __init__(self, name: str, model: str, proc, log: Path):
        self.name, self.model, self.proc, self.log = name, model, proc, log
        self.stopped, self.speeds, self.low = None, [], 100
        self.swap0, self.loaded = _swap_mb(), False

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

    def chat(self, content, max_tokens: int = 200, **kw) -> dict:
        msgs = content if isinstance(content, list) else [{"role": "user", "content": content}]
        body = {"model": "locals", "messages": msgs, "max_tokens": max_tokens, "temperature": 0, "reasoning_effort": "none", **kw}
        t = time.time()
        r = self.post("/v1/chat/completions", body)
        assert "choices" in r, r
        u = r.get("usage") or {}
        if u.get("completion_tokens", 0) >= 16:
            self.speeds.append(round(u["completion_tokens"] / max(time.time() - t, 1e-3), 1))
        return r


def _text(r: dict) -> str:
    return r["choices"][0]["message"].get("content") or ""


@pytest.fixture(scope="module", params=["muse-glimmer", "muse-glimmer-uncensored"])
def srv(request, tmp_path_factory):
    import locals.defaults as d

    model = d.model_id(request.param)
    if not d.muse_ready(model):
        pytest.skip(f"no build in {model}: locals start --model {request.param} makes it")
    big = d.too_big(model)
    if big:
        pytest.skip(big)
    w = d.weights_gb(model) or 0.0
    free = _free_percent() / 100 * d.memory_gb()
    if w + 3.0 > free:  # (a model that would load into swap)
        pytest.skip(f"{model} has {w:.1f} GB of weights and {free:.1f} GB of memory are free now: quit large apps")
    log = tmp_path_factory.mktemp("real") / f"{request.param}.log"
    # (no kernel timing between the requests: it is not what is tested)
    env = dict(os.environ, HF_HUB_OFFLINE="1", LOCALS_TUNE=os.environ.get("LOCALS_TUNE", "off"), LOCALS_DISK_CACHE="0")
    with open(log, "w") as f:
        proc = subprocess.Popen([sys.executable, "-m", "locals.server", "--model", model, "--port", str(PORT), "--cache-gb", "0.5",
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
                if time.time() - t0 > 900:
                    pytest.fail(f"{model} was not loaded after 15 minutes; the server's log: {log}")
                time.sleep(1)
        run.swap0, run.loaded = _swap_mb(), True
        yield run
    finally:
        proc.terminate()
        try:
            proc.wait(60)
        except subprocess.TimeoutExpired:
            proc.kill()
        report = {"name": run.name, "model": model, "weights_gb": round(w, 1), "tokens_per_s": sorted(run.speeds),
                  "lowest_free_percent": run.low, "stopped": run.stopped, "tracebacks": log.read_text().count("Traceback")}
        print("\n" + json.dumps(report), flush=True)
        if os.environ.get("LOCALS_MUSE_REAL_REPORT"):
            with open(os.environ["LOCALS_MUSE_REAL_REPORT"], "a") as f:
                f.write(json.dumps(report) + "\n")
        time.sleep(3)  # (the memory is given back before the next build loads)


def test_the_build_is_the_one_asked_for(srv):
    import locals.defaults as d

    cfg = json.loads((Path(srv.model) / "config.json").read_text())
    assert cfg["model_type"] == "muse_glimmer" and cfg["quantization"]["group_size"] == 128
    assert bool(cfg.get("adapter")) == d.muse_uncensored(srv.model)
    names = [m["id"] for m in json.loads(urllib.request.urlopen(URL + "/v1/models", timeout=10).read())["data"]]
    assert "locals/" + d.short_name(srv.model) in names, names


def test_an_answer_with_its_reasoning_apart(srv):
    r = srv.chat("What is 17 + 25? Reply with only the number.", max_tokens=200)
    msg = r["choices"][0]["message"]
    assert re.sub(r"\D", "", _text(r)) == "42" and r["choices"][0]["finish_reason"] == "stop", r
    # the reply's headers are neither its text nor its reasoning (and its logits are the model's: degraded ones
    # wrote a system prompt of their own here)
    for part in (_text(r), msg.get("reasoning_content") or ""):
        assert "<|message|>" not in part and "to=" not in part and "<|start|>" not in part, r


def test_a_question_with_one_right_answer(srv):
    r = srv.chat("A train leaves at 9:40 and arrives at 11:15 the same morning. How many minutes is the trip? "
                 "End with only the number.", max_tokens=600)
    assert "95" in _text(r), r


TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "The weather in a city now.", "parameters": {
    "type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["C", "F"]}}, "required": ["city"]}}}]


def test_a_tool_is_called_and_its_result_used(srv):
    msgs = [{"role": "user", "content": "What is the weather in Lisbon right now, in Celsius?"}]
    r = srv.chat(msgs, max_tokens=300, tools=TOOLS)
    msg = r["choices"][0]["message"]
    assert r["choices"][0]["finish_reason"] == "tool_calls" and len(msg["tool_calls"]) == 1, r
    call = msg["tool_calls"][0]
    args = json.loads(call["function"]["arguments"])
    assert call["function"]["name"] == "get_weather" and "lisbon" in args["city"].lower(), r
    assert "<atem:" not in _text(r), r
    msgs += [msg, {"role": "tool", "tool_call_id": call["id"], "content": json.dumps({"temperature": 23, "unit": "C", "sky": "overcast"})}]
    r2 = srv.chat(msgs, max_tokens=300, tools=TOOLS)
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
    body = {"model": "locals", "max_tokens": 200, "temperature": 0, "reasoning_effort": "none",
            "messages": [{"role": "user", "content": "Name the four seasons of the year, one a line, nothing else."}]}
    whole = srv.post("/v1/chat/completions", body)["choices"][0]["message"]
    parts = srv.post("/v1/chat/completions", dict(body, stream=True), stream=True)
    deltas = [c.get("delta") or {} for p in parts for c in p.get("choices", [])]
    assert "".join(x.get("content") or "" for x in deltas) == whole["content"]
    assert "".join(x.get("reasoning_content") or "" for x in deltas).strip() == (whole.get("reasoning_content") or "").strip()
    assert all(s in whole["content"].lower() for s in ("spring", "summer", "winter")), whole


def test_code_it_writes_runs(srv, tmp_path):
    r = srv.chat("Write a Python function collatz_steps(n) that returns how many steps the Collatz rule (halve an even "
                 "number, 3n + 1 for an odd one) takes to reach 1 from n. Reply with one python code block and nothing else.",
                 max_tokens=600)
    m = re.search(r"```(?:python)?\n(.*?)```", _text(r), re.S)
    assert m, _text(r)
    (tmp_path / "answer.py").write_text(m[1] + "\nassert collatz_steps(1) == 0 and collatz_steps(6) == 8 and collatz_steps(27) == 111\n")
    p = subprocess.run([sys.executable, "-I", "answer.py"], cwd=tmp_path, capture_output=True, text=True, timeout=30)
    assert p.returncode == 0, (m[1], p.stderr[-500:])
