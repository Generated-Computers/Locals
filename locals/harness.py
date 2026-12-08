"""locals run: a multi-agent harness of locals's own.

    locals run "write inventory.py, cli.py and test_inventory.py: ..." [--dir PROJECT] [--check CMD]

One task, split into parts that agents do at the same time:

1. **Plan.** A part for each code file the task names; otherwise the model's plan
   (JSON, under a schema). Code parts start at once; test parts when the code is in.
2. **Versions in copies.** Every part gets several agents at once (tool loops on the
   server: list, read, write, edit, run, finish), each in its own copy of the
   project, at different temperatures; two whole-task agents race them. They are
   rows of one batch: N agents cost far less than N times one (Qwen3.5-4B on an M2
   Pro: 64 tok/s alone, 271 in all with eight), and their common prompt is
   computed once.
3. **The check after every change.** Each write is followed by the check in that
   agent's copy, whose word goes back with the write; the first copy that passes
   ends the stage (a whole-task agent's, the run).
4. **Pick and repair.** The check combines the parts' versions; the parts its
   output blames get fresh agents, at once, until it passes or stops improving.

The control flow is code: the model writes the plan (when the task names no files)
and does the parts; scheduling, file ownership and the check are the harness's.
"""

from __future__ import annotations

import json
import re
import shutil
import threading
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional

from .plan import (_COPY_SKIP, _DEF, asks_test_changes, cap_parts, _best, _blame, _check_all, _Checks, _failed, _is_test, _key, _merge, _names, _put, _score,
                   _search, make_plan, named_parts, nameable, project_digest, tests_after_code)
from .solve import SKIP_DIRS, brief_output, read_source, run_check, run_shell, write_source

_TEMPS = (None, 0.7, 0.9, 0.5, 1.0, 0.6, 0.8, 0.4)  # version v's temperature (None: the server's, 0.2): the versions differ

SYSTEM = (
    "You are one developer in a team working on one task at the same time; each developer has their own part "
    "and their own files. You work only through the tools. Write a new file with write_file (its whole text); fix a "
    "few lines of a file with edit_file (old text, new text), which is much faster than writing it again. Read any file you need. Run commands (python3, the tests) with run "
    "to check your part. Never write a file that is not yours: another developer is writing it. Python is run as "
    "python3. When your part is written and checked, call finish with one line on what you did.")

TOOLS = [
    {"type": "function", "function": {"name": "list_files", "description": "The files of the project (or of one folder).",
                                      "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}},
    {"type": "function", "function": {"name": "read_file", "description": "The text of a file.",
                                      "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "write_file", "description": "Write the complete text of one of your files.",
                                      "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                                                     "required": ["path", "content"]}}},
    {"type": "function", "function": {"name": "edit_file", "description": "Replace one exact piece of one of your files "
                                      "(old must appear exactly once) with new: a small fix without writing the whole file.",
                                      "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "old": {"type": "string"},
                                                     "new": {"type": "string"}}, "required": ["path", "old", "new"]}}},
    {"type": "function", "function": {"name": "run", "description": "Run a shell command in the project folder (60 s at most).",
                                      "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}},
    {"type": "function", "function": {"name": "finish", "description": "Your part is done: say what you did in one line.",
                                      "parameters": {"type": "object", "properties": {"summary": {"type": "string"}}, "required": ["summary"]}}},
]


def _rel(path: str) -> Optional[str]:
    """A path as the agent gives it, relative to the project: "./" prefixes removed, "" for the project
    itself; None for an absolute path, one with "..", or a name no file can have. (``str.lstrip("./")`` strips
    characters, and turned ".env" into "env".)"""
    p = (path or "").strip()
    while p.startswith("./"):
        p = p[2:]
    if p in ("", "."):
        return ""
    if p.startswith(("/", "~")) or ".." in Path(p).parts or not nameable(p):
        return None
    return p.rstrip("/")


def _chat(base_url: str, body: dict, timeout: float = 900, stop: Optional[threading.Event] = None) -> dict:
    """One chat completion. With ``stop``, setting it closes the connection, and the server stops decoding
    the reply (it cancels a request whose client left): a stopped agent used to finish its reply (a
    3,000-token write_file is over a minute at batch speed), and the next stage waited for it."""
    if stop is None:
        req = urllib.request.Request(base_url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    import http.client
    import socket
    from urllib.parse import urlsplit  # ("import urllib.parse" here made urllib a local name: the branch above raised)

    u = urlsplit(base_url)
    conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=timeout)
    done = threading.Event()

    def watch():
        while not done.wait(0.25):
            if stop.is_set():
                try:
                    if conn.sock is not None:
                        conn.sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                return

    threading.Thread(target=watch, daemon=True).start()
    try:
        conn.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
        r = conn.getresponse()
        data = r.read()
        if r.status >= 400:
            raise RuntimeError(f"HTTP {r.status}: {data[:300].decode(errors='replace')}")
        return json.loads(data)
    finally:
        done.set()
        conn.close()


class Agent:
    """One agent: a tool loop on the locals server, writing only ``owns``."""

    NUDGE = ("Use a tool. If you were about to run the same command again, its result would be the same: change your "
             "files first (write_file), then run it. If your part is done, call finish.")

    def __init__(self, name: str, root: Path, base_url: str, model: str, owns: List[str], prompt: str,
                 max_steps: int = 16, log=None, verify=None, temperature: Optional[float] = None, after_write=None,
                 readonly=(), shared: Optional[str] = None, stage: Optional[str] = None):
        self.name, self.root, self.base_url, self.model = name, Path(root).resolve(), base_url, model  # /var is /private/var
        self.owns, self.max_steps = (owns if isinstance(owns, _AnyFile) else list(owns)), max_steps
        self.messages = team_messages(shared, stage) + [{"role": "user", "content": prompt}]
        self.state, self.steps, self.tokens, self.summary, self.error = "waiting", 0, 0, "", None
        self.wrote: List[str] = []
        self.trace: List[str] = []  # each step, short: the tool, its argument, the start of its result
        self.t0 = self.t1 = None
        self.log = log or (lambda m: None)
        self.verify, self.refused, self.temperature = verify, 0, temperature
        self.after_write = after_write  # after each write: the check's word on the part (back-pressure without a step)
        self.readonly = set(readonly)  # never written, even by an agent that owns every file (the tests that are the check)
        self.stop = threading.Event()  # set by the harness: a sibling finished the part, or time is up
        self.verified = False  # the check agreed that the part (or, for a whole-task agent, the task) is done
        self.won_files: Optional[Dict[str, str]] = None  # a whole-task agent's files as they passed the check
        self.finish_now: Optional[str] = None  # set by after_write: the check has nothing left for this part (its summary)
        # the changes it tried to make to files of other parts, refused: (file, old text or None for a whole file, new
        # text). The run tries each as a version of that file's part (Run._proposals)
        self.proposed: List[tuple] = []
        self.pass_on = False  # set by the run when it has a check to try them by: the agent is told they are passed on
        self.failing: Optional[int] = None  # a whole-task agent: the tests failing in its copy after its last write
        self.unread = False  # ... whose check's output has no summary read here (_ran_tests): not known to be behind

    def _relpath(self, p: str) -> Optional[str]:
        """_rel, and an absolute path inside the agent's own copy as relative: tracebacks print
        /private/var/folders/.../w/inventory.py, small models pass that on, and "no such file" cost them steps."""
        p = (p or "").strip()
        if p.startswith("/"):
            for root in {str(self.root), str(self.root.resolve())}:
                for r in (root, "/private" + root if root.startswith("/var/") else root):
                    if p == r or p.startswith(r.rstrip("/") + "/"):
                        return _rel(p[len(r.rstrip("/")) + 1:])
        return _rel(p)

    def _clean(self, text: str) -> str:
        """Output shown to the agent, with its copy's folder written as the project's (a relative path)."""
        for root in sorted({str(self.root), str(self.root.resolve())}, key=len, reverse=True):
            text = text.replace(root.rstrip("/") + "/", "")
        return text

    def _path(self, p: str) -> Optional[Path]:
        """The path inside the agent's copy, or None if it is not (absolute elsewhere, "..", or through a link out)."""
        rel = self._relpath(p)
        if rel is None:
            return None
        q = (self.root / rel).resolve()
        return q if q == self.root or self.root in q.parents else None

    def _tool(self, name: str, args: dict) -> str:
        if name in ("write_file", "edit_file") and not (args.get("path") or "").strip() and len(self.owns) == 1:
            args = {**args, "path": self.owns[0]}  # an agent with one file that left out the path (Gemma 4 does) means it
        if name == "list_files":
            base = self._path(args.get("path") or ".")
            if base is None or not base.exists():
                return "no such folder"
            out = [str(p.relative_to(self.root)) for p in sorted(base.rglob("*"))
                   if p.is_file() and not (set(p.relative_to(self.root).parts) & SKIP_DIRS)]
            return "\n".join(out[:300]) or "(no files)"
        if name == "read_file":
            p = self._path(args.get("path", ""))
            if p is None or not p.is_file():
                return f"no such file: {args.get('path')}"
            text = read_source(p)
            return text if len(text) <= 6000 else text[:6000] + f"\n... ({len(text) - 6000} more characters)"
        if name == "write_file":
            rel = self._relpath(args.get("path") or "")
            if not rel:
                return "not written: give the file's path, relative to the project"
            if rel in self.readonly:
                return f"not written: {rel} is one of the tests the check runs; change the code, not the tests"
            if rel not in self.owns:
                self.proposed.append((rel, None, args.get("content") or ""))
                return (f"not written: {rel} is not one of your files ({', '.join(self.owns)}); another developer owns it"
                        + (". Your text is passed on as a suggestion; go on with your own files." if self.pass_on else ""))
            p = self._path(rel)
            if p is None:
                return "not written: the path is outside the project"
            if p.is_dir():
                return f"not written: {rel} is a folder"
            p.parent.mkdir(parents=True, exist_ok=True)
            content = args.get("content") or ""
            write_source(p, content if content.endswith("\n") else content + "\n")
            if rel not in self.wrote:
                self.wrote.append(rel)
            return f"wrote {rel} ({len(content)} characters)"
        if name == "edit_file":
            rel = self._relpath(args.get("path") or "")
            if not rel:
                return "not changed: give the file's path, relative to the project"
            if rel in self.readonly:
                return f"not changed: {rel} is one of the tests the check runs; change the code, not the tests"
            if rel not in self.owns:
                self.proposed.append((rel, args.get("old") or "", args.get("new") or ""))
                return (f"not changed: {rel} is not one of your files ({', '.join(self.owns)}); another developer owns it"
                        + (". Your change is passed on as a suggestion; go on with your own files." if self.pass_on else ""))
            p = self._path(rel)
            if p is None or not p.is_file():
                return f"not changed: no such file {rel} (write it with write_file)"
            text, old = read_source(p), args.get("old") or ""
            n = text.count(old) if old else 0
            new_text = text.replace(old, args.get("new") or "", 1) if n == 1 else (_loose_replace(text, old, args.get("new") or "") if n == 0 else None)
            if new_text is None and n > 1:
                return (f"not changed: the old text is in {rel} {n} times, it must be exactly once; give a line or two "
                        "around it too")
            if new_text is None:
                return (f"not changed: the old text is not in {rel}. The lines of {rel} most like it are:\n"
                        f"{_closest(text, old)}\nCopy the old text exactly from these lines and edit again.")
            write_source(p, new_text)
            if rel not in self.wrote:
                self.wrote.append(rel)
            return f"changed {rel}"
        if name == "run":
            code, out = run_shell(args.get("command") or "true", self.root, 60, confine=self.root)
            out = brief_output(out.strip(), self.root)  # (a test run's: without the libraries' source)
            if "Operation not permitted" in out:
                out += "\n(commands write files only in the project's copy you work in, temporary folders and caches)"
            if code is None:
                return "the command ran over 60 s and was stopped" + (f"; its output:\n{out[-1000:]}" if out else "")
            return f"exit {code}\n" + (out[-1500:] if out else "(no output)")
        return f"unknown tool {name}"

    def run(self) -> "Agent":
        self.state, self.t0 = "working", time.time()
        last: List[str] = []
        idle = nudged = quiet = same = 0
        try:
            while self.steps < self.max_steps and not self.stop.is_set():
                if sum(len(str(m.get("content") or "")) + len(json.dumps(m.get("tool_calls") or "")) for m in self.messages) > 90_000:
                    self.trace.append("context too long, ended")  # a model writing more and more of the same: a fresh agent does better
                    break
                self.steps += 1
                body = {"model": self.model, "messages": self.messages, "tools": TOOLS, "tool_choice": "required",
                        "parallel_tool_calls": False, "max_tokens": 3000}
                if self.temperature is not None:
                    body["temperature"] = self.temperature
                try:
                    resp = _chat(self.base_url, body, stop=self.stop)
                except Exception:  # noqa: BLE001
                    if self.stop.is_set():  # its connection closed by the stop
                        self.trace.append("stopped during a reply")
                        break
                    raise
                if self.stop.is_set():  # stopped while the reply was written: its call is not carried out
                    self.trace.append("stopped during a reply")
                    break
                self.tokens += (resp.get("usage") or {}).get("completion_tokens") or 0
                msg = (resp.get("choices") or [{}])[0].get("message") or {}
                calls = msg.get("tool_calls") or []
                if not calls:
                    # The server ends a reply that repeats the previous call (its loop guard). Once, the agent is
                    # told to change something first; twice, it is stuck, and a fresh agent does better.
                    nudged += 1
                    self.trace.append("no call" + (": stuck, ended" if nudged > 1 else ": nudged"))
                    if nudged > 1:
                        break
                    self.messages.append({"role": "assistant", "content": msg.get("content") or ""})
                    self.messages.append({"role": "user", "content": self.NUDGE})
                    continue
                call = calls[0]
                fn = call.get("function") or {}
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except ValueError:
                    args = {}
                self.messages.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": [call]})
                if fn.get("name") == "finish":
                    checked = bool(self.verify) and self.refused < 2  # after two refusals the agent may stop, unverified
                    why = self.verify() if checked else None
                    self.verified = self.verified or (checked and why is None)
                    if why:  # back-pressure: the check, not the agent, says when the part is done
                        self.refused += 1
                        self.trace.append(f"finish refused: {why[-120:]!r}")
                        self.messages.append({"role": "tool", "tool_call_id": call.get("id"),
                                              "content": self._clean(f"Not finished: the check still fails in your part.\n{why}\nFix it, then finish.")})
                        continue
                    self.summary = str(args.get("summary") or "")[:2000]  # a question's answer, too
                    self.messages.append({"role": "tool", "tool_call_id": call.get("id"), "content": "done"})
                    break
                idle = 0 if fn.get("name") in ("write_file", "edit_file") else idle + 1
                quiet = 0 if fn.get("name") in ("write_file", "edit_file") else quiet + 1
                key = json.dumps([fn.get("name"), args], sort_keys=True)
                try:
                    result = self._tool(fn.get("name") or "", args)
                except OSError as e:  # a folder for a file, a file for a folder, ...
                    result = f"error: {e.strerror or e}"
                if fn.get("name") == "run":
                    # A command again with only its numbers changed is the same call when what it says, its numbers
                    # aside, is the same again (print('test1') to print('test20')). A file read a page at a time
                    # (sed -n '1,80p' f, then '81,160p') is not: each page says something else.
                    key = re.sub(r"\d+", "#", key + "\n" + result)
                same = same + 1 if last and last[-1] == key else 1
                last = (last + [key])[-6:]
                self.trace.append(f"{fn.get('name')}({str(args.get('path') or args.get('command') or '')[:50]}) -> {result[:80]!r}")
                if fn.get("name") in ("write_file", "edit_file") and result.startswith(("wrote", "changed")) and self.after_write:
                    word = self.after_write(self)
                    if word:
                        result += "\n" + word
                result = self._clean(result)
                if len(last) >= 3 and len(set(last[-3:])) == 1:  # the same call three times: a loop
                    result += "\n(the same call three times: change your approach, or finish)"
                elif len(last) >= 4 and last[-1] == last[-3] and last[-2] == last[-4]:  # two calls in turn, again and again
                    if len(last) == 6 and last[-5] == last[-1] and last[-6] == last[-2]:
                        self.trace.append("two calls in turn, three times: ended")
                        self.messages.append({"role": "tool", "tool_call_id": call.get("id"), "content": result})
                        break
                    result += "\n(the same two calls again: they change nothing; do something else, or finish)"
                if same >= 5 or (quiet >= 8 and self.wrote):
                    # A loop the server's guard does not see, or an agent that has stopped changing its files: it
                    # ends, and its row goes to the others. (A whole-task agent ran print('test1') to print('test20')
                    # after its last edit, a step each, for the ten minutes its run had left; told after four steps
                    # without a change to write its fix, an agent that reads and runs four more has none.)
                    self.trace.append("the same call five times: ended" if same >= 5 else "eight steps without a change: ended")
                    self.messages.append({"role": "tool", "tool_call_id": call.get("id"), "content": result})
                    break
                if idle >= 4 and self.owns:  # reading and running without writing
                    result += ("\n(You have read and run four times without changing a file. Decide what is wrong, write "
                               "the fix now (edit_file for a few lines, write_file for the whole file): the check runs after every change.)")
                    idle = 0
                self.messages.append({"role": "tool", "tool_call_id": call.get("id"), "content": result})
                self.log(f"{self.name}: {fn.get('name')} {str(args.get('path') or args.get('command') or '')[:60]}")
                if self.finish_now:  # the check ran its tests and blames nothing of this part: done, without a step to say so
                    self.summary = self.finish_now
                    self.trace.append("ended by the check: nothing it reports is in this part")
                    break
        except Exception as e:  # noqa: BLE001
            self.error = f"{type(e).__name__}: {e}"
        self.state, self.t1 = ("failed" if self.error else "done"), time.time()
        return self


_OUTPUT = re.compile(r"(?<![\w/.-])([A-Za-z0-9_][\w./-]*\.(?:json|csv|tsv|txt|md|html|xml|ya?ml|log|ini|toml))(?![\w-])", re.I)


def _outputs(task: str, copy: Path, base: Path) -> Dict[str, str]:
    """Data files the task names (report.json, big_logs.txt) that an agent's commands made or changed
    in its copy, to go with its version: a part that wrote report.py and ran it, as the task said,
    passed in its copy and then failed in the project, where report.json never came."""
    out = {}
    for name in dict.fromkeys(_OUTPUT.findall(task)):
        rel = _rel(name)
        p = copy / rel if rel else None
        if p is None or not p.is_file() or p.stat().st_size > 1 << 20:
            continue
        text = read_source(p)
        if (base / rel).is_file() and read_source((base / rel)) == text:
            continue
        out[rel] = text
    return out


def _loose_replace(text: str, old: str, new: str) -> Optional[str]:
    """``old`` found line by line with each line's surrounding whitespace ignored, then also with blank
    lines ignored (small models copy indentation, trailing spaces and blank lines wrong: Gemma 4's
    edits missed that way again and again, and a third of all repair edits did); the lines it
    matches, once, replaced by ``new``, shifted by the indentation ``old`` was off by (so a loose
    match does not break Python's indentation). None if it matches nowhere or in more than one place."""
    want = [l.strip() for l in old.strip("\n").splitlines()]
    if not want or not any(want):
        return None
    lines = text.splitlines(keepends=True)
    hits = [(i, i + len(want)) for i in range(len(lines) - len(want) + 1) if [l.strip() for l in lines[i:i + len(want)]] == want]
    if not hits:  # blank lines ignored on both sides
        want = [w for w in want if w]
        idx = [i for i, l in enumerate(lines) if l.strip()]
        seen = [lines[i].strip() for i in idx]
        hits = [(idx[k], idx[k + len(want) - 1] + 1) for k in range(len(idx) - len(want) + 1) if seen[k:k + len(want)] == want]
    if len(hits) != 1:
        return None
    a, b = hits[0]
    body = new.strip("\n")
    first_old = next(l for l in old.strip("\n").splitlines() if l.strip())
    have, gave = lines[a][:len(lines[a]) - len(lines[a].lstrip())], first_old[:len(first_old) - len(first_old.lstrip())]
    if body and have != gave:
        out = []
        for l in body.splitlines():
            if not l.strip():
                out.append(l)
            elif have.startswith(gave):  # old was indented less than the file: so is new
                out.append(have[len(gave):] + l)
            elif gave.startswith(have) and l.startswith(gave[len(have):]):  # indented more
                out.append(l[len(gave) - len(have):])
            else:
                out.append(l)
        body = "\n".join(out)
    return "".join(lines[:a]) + (body + "\n" if body else "") + "".join(lines[b:])


def _closest(text: str, old: str, room: int = 40) -> str:
    """The lines of ``text`` most like ``old`` (a line around them), for an edit that missed: the agent
    copies its next old text from them instead of reading the whole file again or rewriting it."""
    import difflib

    lines = text.splitlines()
    want = [l.strip() for l in old.strip("\n").splitlines()] or [""]
    n = min(len(want), max(1, len(lines)))
    target = "\n".join(want)
    best = max(range(max(1, len(lines) - n + 1)),
               key=lambda i: difflib.SequenceMatcher(None, "\n".join(l.strip() for l in lines[i:i + n]), target, autojunk=False).ratio())
    a, b = max(0, best - 1), min(len(lines), best + n + 1)
    return "\n".join(lines[a:min(b, a + room)])


def _project_and_task(task: str, digest: str) -> str:
    """What every agent of a run reads first (known before the plan is: the whole-task agents start on it)."""
    return f"The project as it is:\n{digest}\n\nThe task:\n{task.strip()}"


def _team_parts(parts: List[dict]) -> str:
    return "The team's parts:\n" + "\n".join(f"- part {i}, {p['title']}: {', '.join(p['files'])}" for i, p in enumerate(parts))


def _shared_prompt(task: str, parts: List[dict], digest: str) -> str:
    """What every worker reads first, in the same words (the server computes this prefix once)."""
    return _project_and_task(task, digest) + "\n\n" + _team_parts(parts)


TEST_HINT = (
    "Test the code as it is written: read it in the prompt above and call it the way it works (its functions, their "
    "arguments, what they return). If it reads or writes files relative to the current directory, make a temporary "
    "directory (tempfile.mkdtemp), write a small input there (3 to 5 lines) and run the code with that directory as "
    "the current one (os.chdir in setUp and back in tearDown, or subprocess.run([...], cwd=tmp)). A test that runs a "
    "program checks its exit code with what it printed as the message (r = subprocess.run([...], capture_output=True, "
    "text=True); assert r.returncode == 0, r.stderr), not check=True: a failure then says why. Work the expected "
    "values out by hand from that small input. Run your test before you finish.")


def _texts(root: Path, files: List[str], limit: int = 9000) -> str:
    """The text of ``files`` as they are in ``root``, for a prompt (one read step less for every agent)."""
    out, used = [], 0
    for f in files:
        p = root / f
        if not p.is_file():
            continue
        t = read_source(p)
        if used + len(t) > limit:
            out.append(f"--- {f}: {len(t)} characters, read it with read_file")
            continue
        used += len(t)
        out.append(f"--- {f}\n{t.rstrip()}")
    return "\n".join(out)


ACK = "Understood. Tell me my part."
_STAGE_APART = 1500  # characters of a stage's common text from which it is a message of its own, read once


def team_messages(shared=None, stage: Optional[str] = None) -> List[dict]:
    """What every agent of a run reads first, in the same words: the system message, then (``shared``: the project
    and the task, then the parts; a text, or several, an exchange each) exchanges of their own, before the message
    with the agent's part. The server keeps a
    prompt's state where its last message starts, so what one request has read up to there no later agent of the
    run reads again. As the start of each agent's own message, where it was, every agent started at once read all of
    it (six agents, 2,650 tokens each: 24 s to their first tokens with Qwen3.5-4B on an M4 Pro, 6 s so; a model that
    reads six rows in the time of one, as Qwen3.8-Flash-Next's stand-in does, gains little), and the tests' and the
    repairs' agents read it again. (Not in the system message: the server keeps that state where a
    system message parts from other sessions', which is at the project's first line, unless the rest is long.)"""
    out = [{"role": "system", "content": SYSTEM}]
    for text in ([shared] if isinstance(shared, str) else list(shared or [])):
        out += [{"role": "user", "content": text}, {"role": "assistant", "content": ACK}]
    if stage:  # what the agents of one stage read alike (the code the tests are for; a failing check and the files)
        out += [{"role": "user", "content": stage}, {"role": "assistant", "content": ACK}]
    return out


def solo_prompt(parts: Optional[List[dict]], check: Optional[str] = None) -> str:
    """A whole-task agent's own words, after the run's shared messages (team_messages). ``parts`` None: started
    while the plan is being made, so there is no list of parts above it."""
    files = sorted({f for p in parts or [] for f in p["files"]})
    if parts is None:
        text = ["Your part: the whole task, alone and in a copy of your own: decide which files it needs, and write "
                "every one of them."]
    else:
        text = ["Your part: the whole task, alone and in a copy of your own: not one part of the list above but all of it"
                + (f", every file of the plan.\nYour files: {', '.join(files)}." if files else ", whatever files it needs.")]
    if check:
        text.append(f"The project's check is:\n    {check}\nIt runs after each of your writes, and what it says comes back "
                    "with the write.")
    text.append("Write the files, check them, and finish.")
    return "\n\n".join(text)


def whole_verifier(root: Path, check: str):
    """None when the check passes in ``root``, else the end of its output: for a whole-task agent with no list of
    files (part_verifier asks whether the output names the part's)."""

    def verify() -> Optional[str]:
        ok, out, _ = run_check(check, root, keep=6000, brief=True)
        return None if ok else out[-2000:]

    return verify


def joint_prompt(parts: List[dict]) -> str:
    """A whole-task agent started in a repair round: every file of the plan is its own, in the project as the
    parts left it (the round's shared message shows the failing check and the files)."""
    files = sorted({f for p in parts for f in p["files"]})
    return ("Your part: the whole project, alone and in a copy of your own; the other developers each fix one part "
            "meanwhile, and the first copy the check passes in is taken.\n"
            f"Your files: {', '.join(files) if files else 'every file of the project'}.\n"
            "Find the first failure in the output above and its cause. Where two files disagree (a test runs the code "
            "in a way it does not work; a module is used with other names or arguments than it has), the task's words "
            "say which is right: change the other. Fix it with edit_file (a few lines), or write_file for a whole file: "
            "the check runs after every change, and what it says comes back with it. Go on until it passes, then finish.")


def built_on(parts: List[dict], i: int, root: Optional[Path] = None) -> str:
    """What part ``i`` builds on, as its agents read it: the text of those parts' files ("" if it builds on none).
    The same for every agent of a stage whose parts need the same ones (the tests: every code part)."""
    done = [f for j in parts[i]["needs"] for f in parts[j]["files"]]
    if not done:
        return ""
    shown = _texts(root, done) if root else ""
    return ("Written already, by the parts you build on:\n" + shown if shown else
            f"Written already, by the parts you build on (read them first): {', '.join(done)}.")


def worker_prompt(task: str, parts: List[dict], i: int, digest: str, check: Optional[str] = None,
                  root: Optional[Path] = None, shared: bool = True, split: bool = False) -> str:
    """``shared``: with the project, the task and the parts first (False where they are messages of their own).
    ``split``: without what the part builds on (``built_on``, a message of its own for the stage)."""
    me = parts[i]
    done = [f for j in me["needs"] for f in parts[j]["files"]]
    text = [_shared_prompt(task, parts, digest)] if shared else []
    if done and not split:  # the same for every part that builds on them, so it stays in the shared prefix
        text.append(built_on(parts, i, root))
    text.append(f"Your part: part {i}, {me['title']}.\n{me['instructions']}\nYour files: {', '.join(me['files'])}.")
    if me["files"] and all(_is_test(f) for f in me["files"]):
        text.append(TEST_HINT)
    if check:
        text.append(f"The project's check is:\n    {check}\nIt runs after each of your writes, and what it says comes back "
                    "with the write: failures in your own files or functions are yours to fix; failures in the other parts' "
                    "are not (they may not be finished yet).")
    text.append("The other parts are being written at the same time; use them as the task describes. Write your "
                "files, check them, and finish." if not done else "Write your files, check them, and finish.")
    return "\n\n".join(text)


# a check's output in which tests ran (pytest's "3 failed, 9 passed", unittest's "Ran 12 tests") ...
_RAN_TESTS = re.compile(r"\b[1-9]\d* (?:passed|failed)\b|\bRan [1-9]\d* tests?\b")
# ... and one that says none did: pytest's "no tests ran in 0.01s" and its "1 error in 0.05s" (the tests did not
# load), unittest's "Ran 0 tests" and "NO TESTS RAN"
_NO_TESTS = re.compile(r"\bno tests ran\b|\bRan 0 tests\b|\bNO TESTS RAN\b|\b\d+ errors? in \d[\d.]*s\b")


def _ran_tests(out: str) -> Optional[bool]:
    """Whether the check's output says tests ran: True, False (its summary says none did), or None when it has no
    summary read here (go test's "ok  pkg  0.01s" and "FAIL", node's "# pass 2", a script of the project's own).
    None is not "none ran": nothing is known, and an agent is neither told to finish nor counted as behind."""
    if _RAN_TESTS.search(out):
        return True
    return False if _NO_TESTS.search(out) else None


def _count(out: str) -> Optional[int]:
    """The tests that failed, where the check's output says tests ran (plan._failed), else None."""
    return _failed(out) if _ran_tests(out) else None
_GOES_ON = re.compile(r"[ \t]|\w*(Error|Exception)\b")  # a traceback's next line: indented, or the exception


def _mine(out: str, part: dict, files: Dict[str, str], limit: int = 1500) -> str:
    """The lines of a failing check's output that point at ``part`` (its file names, or a call of a
    function or class it defines), with the traceback line before and what goes on after (the
    AssertionError): a repair agent given the whole output fixed another part's failure, the first
    one listed, and spent its steps on a file it may not change."""
    defs = {n for f, c in files.items() if f.endswith(".py") for n in _DEF.findall(c) if len(n) > 2}
    lines = out.splitlines()
    keep: List[int] = []
    for i, line in enumerate(lines):
        if any(_names(f, line) for f in part["files"]) or any(re.search(r"\b" + re.escape(n) + r"\(", line) for n in defs):
            if i and lines[i - 1].strip().startswith('File "'):
                keep.append(i - 1)
            keep.append(i)
            j = i + 1
            while j < len(lines) and j < i + 4 and _GOES_ON.match(lines[j]):
                keep.append(j)
                j += 1
    return "\n".join(lines[j] for j in sorted(set(keep)))[-limit:]


_IMPORT = re.compile(r"^[ \t]*(?:from[ \t]+([\w.]+)[ \t]+import[ \t]+([\w, \t]+)|import[ \t]+([\w.]+))", re.M)


def _uses(parts: List[dict], cur: List[Dict[str, str]], i: int) -> List[int]:
    """The other code parts whose Python files part ``i``'s files import (cli.py's "from inventory import
    Inventory" -> the part that writes inventory.py; "from . import counting" -> textstats/counting.py)."""
    mods = set()
    for f, c in cur[i].items():
        if f.endswith(".py"):
            for frm, names, imp in _IMPORT.findall(c):
                if imp:
                    mods.add(imp)
                elif frm.strip("."):
                    mods.add(frm.lstrip("."))
                else:  # from . import a, b
                    mods.update(n.strip() for n in names.split(",") if n.strip())
    out = []
    for j, p in enumerate(parts):
        mod = [f[:-3].replace("/", ".") for f in p["files"] if f.endswith(".py") and not _is_test(f)]
        if j != i and any(m == x or x.endswith("." + m) or m.endswith("." + x.rsplit(".", 1)[-1]) for m in mods for x in mod):
            out.append(j)
    return out


def failing(parts: List[dict], check: str, out: str, root: Optional[Path] = None) -> str:
    """What every fixer of a round reads alike: the check, the end of its output, the parts' files as they are."""
    files = [f for p in parts for f in p["files"]]
    text = f"All parts are written, and the project's check fails:\n    {check}\nIts output (the end of it):\n{out[-2500:]}"
    shown = _texts(root, files, limit=5000) if root else ""
    if shown:  # every fixer of this round reads the same project: a shared prefix
        text += "\n\nThe project's files now:\n" + shown
    return text


def fixer_prompt(task: str, parts: List[dict], i: int, digest: str, check: str, out: str,
                 root: Optional[Path] = None, blamed: Optional[List[int]] = None, users: Optional[List[str]] = None,
                 shared: bool = True, split: bool = False, tried: Optional[List[str]] = None) -> str:
    """``split``: without the round's own text (``failing``, a message of its own for the round's fixers)."""
    me = parts[i]
    text = [_shared_prompt(task, parts, digest)] if shared else []
    if not split:
        text.append(failing(parts, check, out, root))
    text.append(f"Your part: part {i}, {me['title']}. Your files: {', '.join(me['files'])}.")
    mine = _mine(out, me, {f: read_source((root / f)) for f in me["files"] if (root / f).is_file()} if root else {})
    if mine:  # the failures other parts' fixers work on are not this one's
        text.append(f"What fails in your files (from the output above):\n{mine}")
    if users:  # a part repaired because the failing part, repaired alone, did not get better
        text.append(f"What fails shows in {', '.join(users)}, which use{'s' if len(users) == 1 else ''} your files, and fixing "
                    f"{'it' if len(users) == 1 else 'them'} alone did not help: the cause may be in your code. Read how your code "
                    "is called there, and fix your side (how it loads, stores, computes or returns things).")
    if tried:  # a part the output does not name, which other parts' agents tried to change
        text.append(f"The developer{'s' if len(tried) > 1 else ''} of {', '.join(tried)} tried to change your files while "
                    "working on theirs, which they may not: the cause of what fails may be in your code. Read how it is used "
                    "there, run it the way they do, and fix your side.")
    tests_only = blamed is not None and all(parts[j]["files"] and all(_is_test(f) for f in parts[j]["files"]) for j in blamed)
    if tests_only:
        text.append("The check blames the tests only, so take the code as right: make the tests check what the task "
                    "asks, calling the code the way it works. " + TEST_HINT)
    text.append("Find in the output what fails in your files and why. Fix it first (edit_file for a few lines, write_file "
                "for the whole file): the check runs after every change, and what it says comes back with it. Repeat "
                "until what fails is no longer in your files; then finish.")
    return "\n\n".join(text)


def _progress(out: str, before: str) -> bool:
    """Whether a repair round got somewhere: fewer failed tests (code that loads, where it did not), or as
    many but another failure (the tests fixed, and the code they then found wrong)."""
    now, was = _score(out, None)[:2], _score(before, None)[:2]
    return now < was or (now == was and _key(out) != _key(before))


def part_verifier(root: Path, check: Optional[str], parts: List[dict], i: int):
    """None when the check passes or blames other parts only; else the end of its output."""
    if not check:
        return None

    def verify() -> Optional[str]:
        ok, out, _ = run_check(check, root, keep=6000, brief=True)
        if ok:
            return None
        cur = [{f: read_source((root / f)) for f in p["files"] if (root / f).is_file()} for p in parts]
        return out[-2000:] if i in _blame(out, parts, cur) else None

    return verify


# Linked into every copy of the project, not copied (big, and the check may run from them); top level only.
_LINK_DIRS = (".venv", "venv", "env", "node_modules")
def _hold_stops(got: List[int]):
    """Ctrl-C, SIGTERM and SIGHUP held off (recorded in ``got``) while the run's files are renamed into the project:
    a stop between two renames left some written, and said none was. Returns what lets them in again."""
    import signal

    if threading.current_thread() is not threading.main_thread():
        return lambda: None
    old = {s: signal.signal(s, lambda n, f: got.append(n)) for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}

    def let_in():
        for s, h in old.items():
            signal.signal(s, h if h is not None else signal.SIG_DFL)

    return let_in


class Run:
    """One locals run: plan, workers in parallel, check, fixers in parallel.

    Every agent works in a copy of a staging copy of the project; the project itself is written
    once, at the end, and only when the check passes (or there is no check): a run that fails, is
    stopped or crashes leaves it as it was, and keeps its best attempt in ``keep_dir``."""

    def __init__(self, task: str, root: Path, base_url: str, model: str, check: Optional[str], max_parts: int = 8,
                 workers: int = 0, rounds: int = 2, max_steps: int = 10, log=print, status=None, versions: int = 3,
                 race: int = 2, head: float = 0, keep_dir: Optional[Path] = None, at_once: int = 6):
        self.project = Path(root).resolve()
        self.root = self.project  # the staging copy, once go() has made it
        self.task, self.base_url, self.model, self.check = task, base_url, model, check
        self.given_check = check  # the run's own check (None: the tests the parts write become one)
        self.k = max(1, versions if workers != 1 else 1)
        # Agents in flight at most, the whole-task ones included (--at-once). Six: the prompt cache must hold their
        # conversations (Qwen3.5-4B, 16 GB: with eight agents of 10k tokens a third of the steps found nothing cached),
        # and each agent more slows every other (an M4 Pro, the same model: an agent's reply at 67 tokens/s alone, 13
        # to 20 with six, as each one's step holds the rows up while its prompt is read)
        self.at_once = max(1, at_once)
        self.max_parts, self.workers, self.rounds, self.max_steps = max_parts, workers, rounds, max_steps
        self.log, self.status = log, status or (lambda agents: None)
        self.keep_dir = keep_dir
        self.agents: List[Agent] = []
        self.report: dict = {}
        self.solved = threading.Event()  # some agent's copy passes the whole check: every agent stops
        # whether the check passing means the task is done: not when it passed before any change (a feature added
        # to a project whose tests pass), where it only guards that nothing breaks
        self.check_ends = True
        self.won = threading.Event()  # a whole-task agent's copy passes the check: the run is done
        self.solo: List[Agent] = []
        self.solos = race  # whole-task agents racing the parts (a task one agent does fast is not slowed by the split)
        self.head = head  # seconds the whole-task agents run alone first
        self._copies: List[Path] = []
        self._parts: List[dict] = []
        self.touched: set = set()  # files the run wrote into the staging copy
        self.readonly: set = set()  # files no agent writes (see _owned)
        self._links: List[str] = []  # top-level folders linked into the copies, not copied (see go)
        self._start: dict = {}  # the project's files at the start: relative path -> sha1 (see _finish)
        self.shared: Optional[List[str]] = None  # the project and the task, then the parts once the plan is made: team_messages
        self._failing: Optional[int] = None  # the tests that fail in the staging copy as the next agents copy it (None: not known)
        self._proposed: Dict[int, List[Dict[str, str]]] = {}  # the last stage's suggested versions of parts (_proposals)
        self._proposers: Dict[int, List[str]] = {}  # and whose agents suggested them: the part -> their files

    # -- the plan -----------------------------------------------------------------------------------
    def plan(self) -> List[dict]:
        t0 = time.time()
        parts = make_plan(self.base_url, self.model, self.task, project_digest(self.project), project=self.project, log=self.log)
        parts = self._owned(cap_parts(parts, self.max_parts, self.log) if parts else [])
        parts = tests_after_code(parts) if parts else []
        if not parts:  # nothing to split: one part, every file the agent decides (normalize drops parts without files)
            parts = [{"title": "the whole task", "files": [], "instructions": "Do the whole task.", "needs": []}]
        if self.workers == 1:  # the single-agent baseline: one agent owns every file, with the parts' steps
            self.max_steps *= max(1, len(parts))
            parts = [{"title": "the whole task", "files": sorted({f for p in parts for f in p["files"]}),
                      "instructions": "Do the whole task.", "needs": []}]
        self.report["plan_s"] = round(time.time() - t0, 1)
        self.report["parts"] = [{"title": p["title"], "files": p["files"], "needs": p["needs"]} for p in parts]
        return parts

    def _owned(self, parts: List[dict]) -> List[dict]:
        """Each file owned by one part (the first that names it: two parts writing one file at once
        would leave the last one's); and with a check, the test files that exist are not anyone's,
        unless the task asks to change tests: they are the check, and an agent that rewrote them could
        make it pass ("fix inventory.py so that test_inventory.py passes")."""
        free = self._protect()
        seen, kept, out = set(), [], []
        for p in parts:
            files = []
            for f in p["files"]:
                if f in seen:
                    continue
                if not free and _is_test(f) and (self.project / f).exists():
                    kept.append(f)
                    continue
                seen.add(f)
                files.append(f)
            if files:
                out.append({**p, "files": files})
        if kept:
            self.report["tests_kept"] = kept
            self.log("the tests that exist stay as they are (they are the check): " + ", ".join(kept))
        return out

    def _protect(self) -> bool:
        """Sets ``readonly`` (see _owned); whether the tests are free to change. Before the plan: the whole-task
        agents that start while it is made must not write them either."""
        free = asks_test_changes(self.task) or not self.check
        if not free:  # also out of reach of an agent that owns every file (the whole task, a plan without files)
            self.readonly = {str(f.relative_to(self.project)) for f in self.project.rglob("*.py")
                             if _is_test(str(f.relative_to(self.project))) and not (set(f.relative_to(self.project).parts) & SKIP_DIRS)}
        return free

    # -- agents ------------------------------------------------------------------------------------
    def _run_agents(self, agents: List[Agent], groups: Optional[Dict[int, List[Agent]]] = None) -> None:
        """All at once: every agent is a request in flight, one row of the server's batch. In a group
        (the versions of one part), the first version the check confirms stops the others; when all but
        a few agents are done, the rest get half the time so far (20 s at least), then stop."""
        threads = [threading.Thread(target=a.run, daemon=True) for a in agents]
        t0, cut = time.time(), None
        for t in threads:
            t.start()
        while any(t.is_alive() for t in threads):
            if self.solved.is_set() or self.won.is_set():
                for a in agents:
                    a.stop.set()
            for g in (groups or {}).values():
                if any(a.verified for a in g):
                    for a in g:
                        a.stop.set()
            alive = sum(t.is_alive() for t in threads)
            if cut is None and len(threads) > 1 and alive <= max(1, len(threads) // 4):  # not a lone agent
                cut = time.time() + max(20.0, 0.5 * (time.time() - t0))
            if cut is not None and time.time() > cut:
                for a in agents:
                    a.stop.set()
            self.status(self.agents)
            time.sleep(0.5)

    def _after_write(self, parts: List[dict], i: int, before: Optional[int] = None):
        """The check, run in the agent's copy after each of its writes; its word goes back with the
        write's result, so the agent sees what still fails without spending a step to run it (small
        models spent half their steps running the check and reading its output). A copy that passes
        the whole check ends the stage for every agent. ``before``: the tests that failed where the
        agent's copy started (None: not known), by which a write is seen to have fixed something."""

        def after(a: Agent) -> Optional[str]:
            t = time.time()
            ok, out, _ = run_check(self.check, a.root, keep=6000, brief=True)
            if time.time() - t > 30:  # a slow check: once is enough
                a.after_write = None
            if ok and not self.check_ends:
                return "The project's check still passes."
            if ok:
                a.verified = True
                self.solved.set()
                return "The project's check passes now. Call finish."
            cur = [{f: read_source((a.root / f)) for f in p["files"] if (a.root / f).is_file()} for p in parts]
            if i in _blame(out, parts, cur):
                return "The project's check after this write still fails in your part:\n" + out[-1500:]
            mine = parts[i]["files"]
            ran = _ran_tests(out)
            if ran is False:
                # (the code stage of a task that writes its own tests: every agent ran the check itself next, read
                # "no tests ran", and some went on looking for them)
                # (told it might try its own code with python3, a 4B did so for its ten steps: a part that imports
                # another's file cannot run in its copy, where that file is not yet)
                return ("The project's check after this write ran no tests yet (they are written after the code, or "
                        "cannot load until the other parts are in): do not run it yourself. When your files are written, "
                        "call finish.")
            now = _failed(out) if ran else None  # (a summary not read here: as before, the agent decides)
            if mine and all((a.root / f).is_file() for f in mine) and before is not None and now is not None and now < before:
                # Tests ran, fewer fail than where this copy started, and nothing they report is in this part, whose
                # files are all written: the write fixed what was the part's, and finish would be allowed
                # (part_verifier). The agent ends here: told only that nothing was in its files, a 4B went on reading
                # and running for five more steps and tried to fix the other parts' files, and its stage waited for it
                # (a part done after 8 s held the next stage until 21 s, and its row slowed the others meanwhile).
                # Not without fewer failures: tests that run the code as a program name only themselves when it
                # fails, and a fixer of that code was ended after an edit that fixed nothing.
                a.verified = True
                a.finish_now = "the check reports nothing in " + ", ".join(mine)
                return "The project's check after this write: nothing it reports is in your files. Your part is done."
            return "The project's check after this write: nothing it reports is in your files."

        return after

    def _warm(self, stage: Optional[str] = None) -> None:
        """The run's shared messages read once, by a request of one token, before the agents start: the server keeps
        the state where the request's last message starts, and each agent then starts from it. Without this the
        agents of the first stage arrive together, find nothing kept, and each reads them (the rows of one pass, so
        six times the work). A request that fails changes nothing: the agents read them themselves."""
        t = time.time()
        try:
            _chat(self.base_url, {"model": self.model, "max_tokens": 1, "tools": TOOLS,
                                  "messages": team_messages(self.shared, stage) + [{"role": "user", "content": "Ready?"}]}, timeout=600)
        except Exception:  # noqa: BLE001
            pass
        self.report["warm_s"] = round(self.report.get("warm_s", 0) + time.time() - t, 1)

    def _start_solo(self, parts: Optional[List[dict]], digest: str) -> List[threading.Thread]:
        """Whole-task agents, each in its own copy, racing the parts in the same batch: the first whose
        copy passes the check wins the run. One agent alone did the easy tasks in a fifth of the time
        the parts took (code, then tests, then the pick); the parts did the hard ones it failed.
        ``parts`` None: the plan is still being made (a call to the model, 10 to 20 s in which nothing else
        ran): they start on the project and the task alone, and decide their files themselves."""
        files = sorted({f for p in parts or [] for f in p["files"]})
        whole = [{"title": "the whole task", "files": files, "instructions": "Do the whole task: every file of the plan.",
                  "needs": []}]
        threads = []
        for v in range(self.solos):
            d = self._copy(f"s{v}")
            a = Agent(f"s{v}", d, self.base_url, self.model, files or _AnyFile(),
                      solo_prompt(parts, self.check), self.max_steps * (len(parts) if parts else 3),
                      verify=part_verifier(d, self.check, whole, 0) if files else whole_verifier(d, self.check),
                      temperature=_TEMPS[v % len(_TEMPS)],
                      after_write=self._solo_word, readonly=self.readonly, shared=list(self.shared or []))
            self.solo.append(a)
            self.agents.append(a)
            t = threading.Thread(target=a.run, daemon=True)
            t.start()
            threads.append(t)
        return threads

    def _renew_solo(self, parts: List[dict], r: int, stage: str) -> List[threading.Thread]:
        """Whole-task agents for repair round ``r``, in place of the ones that have ended or are behind: each in a
        copy of the project as the parts and the repairs left it, shown the failing check and the files as the
        round's fixers are (``stage``, read once), with every file its own. A failure between two parts (the
        tests run cli.py with arguments it does not take) has no part to blame: a fixer of one side changed it to
        fit the other while the other's fixer did the same, and four rounds left the same five tests failing.
        One still running is stopped when its copy is no further than the project (as many tests failing after
        its last write, or more, or none run): it has its own files by then and a conversation as long as the
        run (one wrote 2,000 tokens a step for nine minutes, the run waiting for it), and the project is the
        better start. One that is ahead goes on."""
        for a in self.solo:
            if a.state not in ("done", "failed") and not a.stop.is_set():
                ahead = a.failing is not None and (self._failing is None or a.failing < self._failing)
                if not ahead and not a.unread:  # (a check whose summary is not read here: it goes on, as before)
                    a.trace.append(f"stopped for repair round {r}: its copy is no further than the project")
                    a.stop.set()
        alive = sum(1 for a in self.solo if a.state not in ("done", "failed") and not a.stop.is_set())
        n = min(self.solos - alive, self.at_once - alive - 1)  # (a row at least is the fixers')
        if n <= 0 or self.won.is_set():
            return []
        if len(stage) >= _STAGE_APART:
            self._warm(stage)
        files = sorted({f for p in parts for f in p["files"]})
        whole = [{"title": "the whole task", "files": files, "instructions": "", "needs": []}]
        threads = []
        for v in range(n):
            d = self._copy(f"j{r}.{v}")
            a = Agent(f"j{r}.{v}", d, self.base_url, self.model, files or _AnyFile(), joint_prompt(parts),
                      self.max_steps * 2, verify=part_verifier(d, self.check, whole, 0),
                      temperature=_TEMPS[(r + v) % len(_TEMPS)], after_write=self._solo_word, readonly=self.readonly,
                      shared=self.shared, stage=stage)
            self.solo.append(a)
            self.agents.append(a)
            t = threading.Thread(target=a.run, daemon=True)
            t.start()
            threads.append(t)
        return threads

    def _solo_word(self, a: Agent) -> Optional[str]:
        t = time.time()
        ok, out, _ = run_check(self.check, a.root, keep=6000, brief=True)
        if time.time() - t > 30:
            a.after_write = None
        if ok and not self.check_ends:
            return "The project's check still passes."
        if ok:
            if a.won_files is None:  # its files as they passed (the agent may go on and change them)
                names = sorted({f for p in self._parts for f in p["files"]} | set(a.wrote))
                a.won_files = {f: read_source((a.root / f)) for f in names if (a.root / f).is_file()}
                a.won_files.update(_outputs(self.task, a.root, self.root))
            a.verified = True
            self.won.set()
            a.stop.set()
            return "The project's check passes now. Call finish."
        a.failing, a.unread = _count(out), _ran_tests(out) is None
        return "The project's check after this change still fails:\n" + out[-1500:]

    def _take_solo(self) -> Optional[str]:
        """A winning whole-task agent's files, as they passed, into the staging copy if the check passes
        there too; its output, or None (and the staging copy as it was). What the parts put in the staging copy
        that the winner's copy does not have is taken out with it: an agent that started while the model planned
        names its own files (todo_list_json.py where the plan said todo_json.py), and its todo_list.py beside
        the parts' todo_json.py and their tests failed a check that its own copy had passed."""
        for a in self.solo:
            if a.won_files is None:
                continue
            gone = [f for f in sorted(self.touched) if f not in a.won_files and (self.root / f).is_file() and not (a.root / f).is_file()]
            before = {f: (read_source((self.root / f)) if (self.root / f).is_file() else None) for f in list(a.won_files) + gone}
            for f in gone:
                (self.root / f).unlink()
            self._stage(a.won_files)
            ok, out, _ = run_check(self.check, self.root, keep=8000, brief=True)
            if ok:
                self.report["won_by"] = a.name
                return out
            for f, c in before.items():  # put back what was there
                if c is None:
                    (self.root / f).unlink(missing_ok=True)
                else:
                    _put(self.root, {f: c})
        return None

    def _more(self, n: int) -> int:
        """Versions for the tests and the repairs: ``n`` more than the code's (they start with fewer parts,
        so the batch has the rows); one for the single-agent baseline."""
        return 1 if self.workers == 1 else self.k + n

    # -- copies ------------------------------------------------------------------------------------
    def _copy(self, tag: str, src: Optional[Path] = None) -> Path:
        """A copy of the staging copy (or ``src``) as it is now, for one agent: its own files to write, its own
        check. Caches and .git are left out; .venv and node_modules are links to the project's own, at the top and
        further down (a monorepo's packages/web/node_modules was copied for every agent)."""
        import os
        import shutil
        import tempfile

        src = (src or self.root).resolve()
        base = Path(tempfile.mkdtemp(prefix=f"locals-run-{tag}-"))
        self._copies.append(base)  # before the copy: a copy that fails half-way is removed too

        nested: List[Path] = []

        def ignore(d, names):
            skip = {n for n in names if n in _COPY_SKIP}
            if Path(d).resolve() != src:
                for n in names:
                    p = os.path.join(d, n)
                    if (os.path.isdir(p) and not os.path.islink(p)
                            and (n == "node_modules" or (n in _LINK_DIRS and os.path.isfile(os.path.join(p, "pyvenv.cfg"))))):
                        skip.add(n)
                        nested.append(Path(d).resolve().relative_to(src) / n)
            # sockets and pipes (a dev server's socket in the project): nothing to copy, and copytree failed on them
            skip |= {n for n in names if not os.path.islink(os.path.join(d, n)) and not os.path.isdir(os.path.join(d, n))
                     and not os.path.isfile(os.path.join(d, n))}
            if Path(d).resolve() == src:
                skip |= {n for n in names if n in self._links}
            return skip

        d = base / "w"
        shutil.copytree(src, d, symlinks=True, ignore=ignore, ignore_dangling_symlinks=True)
        for dirpath, dirnames, filenames in os.walk(d):  # a relative link out of the project would dangle here
            for name in dirnames + filenames:
                link = Path(dirpath) / name
                if link.is_symlink() and not os.path.isabs(os.readlink(link)):
                    orig = src / link.relative_to(d)
                    target = Path(os.path.realpath(orig))
                    if target != src and src not in target.parents:
                        link.unlink()
                        os.symlink(target, link)
        for name in self._links:
            if not (d / name).exists():
                os.symlink(self.project / name, d / name)
        for rel in nested:
            os.symlink(src / rel, d / rel)
        return d

    def _drop(self, a: "Agent") -> None:
        """An agent's copy, once its files are read (the copies of a long run took the disk: one per agent)."""
        import shutil

        base = a.root.parent.resolve()  # (the agent's is resolved: /private/var/..., the list's /var/...)
        for d in [d for d in self._copies if d.resolve() == base]:
            self._copies.remove(d)
            shutil.rmtree(d, ignore_errors=True)

    def _stage(self, files: Dict[str, str]) -> None:
        """Files into the staging copy (the project is written at the end, from there); a file whose
        text is what the staging copy has is left as it is (not rewritten with a final newline)."""
        changed = {}
        for f, c in files.items():
            p = self.root / f
            try:
                same = p.is_file() and read_source(p) == c
            except OSError:
                same = False
            if not same:
                changed[f] = c
        _put(self.root, changed)
        self.touched.update(changed)

    def _proposals(self, parts: List[dict], agents: List[Agent]) -> Dict[int, List[Dict[str, str]]]:
        """Versions of parts made from what agents of other parts tried to change in them (``Agent.proposed``), on
        the staging copy's files as they are: a test writer that found the bug in cli.py tried three times to edit
        it, was refused each time, and the round's fixers were set on the two parts the output named. The check
        picks among these as among the versions the part's own agents wrote; they cost no model time."""
        owner = {f: j for j, p in enumerate(parts) for f in p["files"]}
        out: Dict[int, List[Dict[str, str]]] = {}
        for a in agents:
            texts: Dict[str, str] = {}
            for f, old, new in a.proposed:
                if f not in owner or f in self.readonly:
                    continue
                if old is None:
                    texts[f] = new if new.endswith("\n") else new + "\n"
                    continue
                base = texts.get(f)
                if base is None:
                    base = read_source(self.root / f) if (self.root / f).is_file() else ""
                n = base.count(old) if old else 0
                text = base.replace(old, new, 1) if n == 1 else (_loose_replace(base, old, new) if n == 0 and old else None)
                if text is not None:
                    texts[f] = text
            for j in sorted({owner[f] for f in texts}):
                cur = {g: read_source(self.root / g) for g in parts[j]["files"] if (self.root / g).is_file()}
                v = {**cur, **{f: t for f, t in texts.items() if owner[f] == j}}
                if v != cur and v not in out.setdefault(j, []):
                    out[j].append(v)
                    self._proposers[j] = sorted(set(self._proposers.get(j, [])) | set(a.owns))
        return {j: v for j, v in out.items() if v}

    def _current(self, parts: List[dict]) -> List[Dict[str, str]]:
        return [{f: read_source((self.root / f)) for f in p["files"] if (self.root / f).is_file()} for p in parts]

    def _versions(self, parts: List[dict], todo: List[int], k: int, prompt, tag: str, stage=None) -> Dict[int, List[Dict[str, str]]]:
        """``k`` agents for each part in ``todo`` (fewer when that is more than ``self.at_once`` agents),
        all at once, each in its own copy of the project; the versions of the part's files they leave
        (an agent that wrote nothing leaves none). The cap is memory: each agent's conversation stays
        in the server's prompt cache only while they all fit (Qwen3.5-4B, 16 GB: about eight agents
        of 5k tokens; with twelve, every step prefilled its whole prompt again)."""
        self._proposed, self._proposers = {}, {}
        if self.won.is_set():  # a whole-task agent passed: nothing more to do
            return {i: [] for i in todo}
        room = self.at_once - sum(1 for a in self.solo if a.state not in ("done", "failed") and not a.stop.is_set())
        k = max(1, min(k if self.check else 1, max(1, room) // max(1, len(todo))))  # no check: nothing to pick by
        self.solved.clear()
        # What the stage's agents read alike (``stage(i)``: the code the tests are for, a failing check and the files),
        # as a message of its own, read once before they start where several agents share it and it is long enough
        # for the server to keep a state after it. Short, or one agent's alone: the start of the agent's own message.
        texts = {i: (stage(i) if stage else "") or "" for i in todo}
        apart = {t for t in set(texts.values()) if len(t) >= _STAGE_APART and sum(k for i in todo if texts[i] == t) > 1}
        for t in sorted(apart):
            self._warm(t)
        jobs = []
        for i in todo:
            for v in range(k):
                d = self._copy(f"{tag}{i}.{v}")
                own = prompt(i, v) if texts[i] in apart or not texts[i] else texts[i] + "\n\n" + prompt(i, v)
                a = Agent(f"{tag}{i}.{v}", d, self.base_url, self.model, parts[i]["files"] or _AnyFile(), own,
                          self.max_steps, verify=part_verifier(d, self.check, parts, i), temperature=_TEMPS[v % len(_TEMPS)],
                          after_write=self._after_write(parts, i, self._failing) if self.check else None, readonly=self.readonly,
                          shared=self.shared, stage=texts[i] if texts[i] in apart else None)
                a.pass_on = bool(self.check)
                jobs.append((i, a))
        self.agents += [a for _, a in jobs]
        groups: Dict[int, List[Agent]] = {}
        for i, a in jobs:
            groups.setdefault(i, []).append(a)
        self._run_agents([a for _, a in jobs], groups)
        self._proposed = self._proposals(parts, [a for _, a in jobs])  # (before the pick: on the files they worked from)
        out: Dict[int, List[Dict[str, str]]] = {i: [] for i in todo}
        for i, a in jobs:
            files = {f: read_source((a.root / f)) for f in (parts[i]["files"] or a.wrote) if (a.root / f).is_file()}
            if files:
                files.update(_outputs(self.task, a.root, self.root))
            if files and a.wrote and files not in out[i]:
                out[i].append(files)
            self._drop(a)
        return out

    def _pick(self, parts: List[dict], options: List[List[Dict[str, str]]], current_out: Optional[str]) -> tuple:
        """The best combination of the parts' versions by the check (whole versions first, then a
        part-by-part search), written into the staging copy. Every part has at least one option (an
        empty one: the part as it is). Returns (passed, output)."""
        from types import SimpleNamespace

        n = len(options)
        if n == 0 or any(not o for o in options):
            ok, out, _ = run_check(self.check, self.root, keep=8000, brief=True)
            return ok, out
        checks = _Checks(SimpleNamespace(ws=self.root, race=SimpleNamespace(check=self.check)), brief=True)
        longest = max(len(o) for o in options)
        diag = list(dict.fromkeys(tuple(min(v, len(options[i]) - 1) for i in range(n)) for v in range(longest)))
        results = _check_all(options, checks, diag)
        tried = set(diag)
        if not any(ok for _, ok, _ in results):
            results += _search(options, checks, tried, results + ([((0,) * n, False, current_out)] if current_out else []))
        best = _best(results, _key(current_out) if current_out else None)
        if best is None:  # nothing was checked: what the staging copy says
            ok, out, _ = run_check(self.check, self.root, keep=8000, brief=True)
            return ok, out
        if current_out is not None and not best[1] and _score(best[2], _key(current_out)) >= _score(current_out, _key(current_out)):
            return False, current_out  # nothing better than what the project has
        self._stage(_merge(options, best[0]))
        self.report.setdefault("picks", []).append({"checked": len(results), "passed": best[1]})
        return best[1], best[2]

    # -- the run -----------------------------------------------------------------------------------
    def go(self) -> dict:
        """The run; the project is written only at the end (see the class). Exceptions and Ctrl-C
        propagate, with the copies removed and the project untouched."""
        import shutil

        from .solve import manifest

        t0 = time.time()
        ok, out, checks, fixes, solo = False, None, [], [], []
        # .venv / venv / env are linked only where they are environments (a source package may be called env)
        self._links = [n for n in _LINK_DIRS if (self.project / n).is_dir()
                       and (n == "node_modules" or (self.project / n / "pyvenv.cfg").exists())]
        self._start = manifest(self.project)
        finished = False
        try:
            self.root = self._copy("stage", self.project)
            digest = project_digest(self.root, limit=6000)
            self.shared = [_project_and_task(self.task, digest)]  # (the parts follow, once there is a plan)
            self._protect()
            # The plan, in a thread: when it is a call to the model (the task names no files), the check runs on the
            # project meanwhile and the whole-task agents start, which need no plan
            asked = self.workers != 1 and named_parts(self.task, self.project) is None
            planned: list = []

            def plan_it():
                try:
                    planned.append(self.plan())
                except BaseException as e:  # noqa: BLE001  # (raised again below, in the run's own thread)
                    planned.append(e)

            planner = threading.Thread(target=plan_it, daemon=True)
            planner.start()
            warm = None
            if not asked:
                planner.join()  # (no call: at once)
                if planned and not isinstance(planned[0], BaseException):
                    self.shared = self.shared + [_team_parts(planned[0])]
                    if self.workers != 1:  # (a lone agent reads its prompt itself, once)
                        warm = threading.Thread(target=self._warm, daemon=True)
                        warm.start()  # while the check runs on the project as it is
            if self.check:
                self.report["passed_before"], first = run_check(self.check, self.root, keep=6000, brief=True)[:2]
                self._failing = _count(first)
                if self.report["passed_before"]:
                    # every first write would "pass": the agents stopped at once and a half-done task was written
                    self.check_ends = False
                    self.log("the check passes before any change: it keeps the project from breaking, but cannot tell "
                             "when the task is done, so the agents finish their parts")
            if asked and self.check and self.solos and self.check_ends and planner.is_alive():
                # (they read the project and the task, which the parts' agents then find read: no request to warm it)
                solo = self._start_solo(None, digest)
            while planner.is_alive():
                self.status(self.agents)
                planner.join(timeout=0.5)
            if isinstance(planned[0], BaseException):
                raise planned[0]
            parts = self._parts = planned[0]
            self.log(f"plan ({self.report['plan_s']:.0f}s): " + "; ".join(
                f"[{i}] {', '.join(p['files']) or p['title']}" + (f" after {p['needs']}" if p["needs"] else "")
                for i, p in enumerate(parts)))
            n = len(parts)
            code = [i for i, p in enumerate(parts) if not p["needs"]]
            later = [i for i in range(n) if i not in code]
            if asked:
                self.shared = self.shared + [_team_parts(parts)]
                if self.workers != 1 and not solo:  # (asked, and no whole-task agent read the project meanwhile)
                    warm = threading.Thread(target=self._warm, daemon=True)
                    warm.start()
            if warm is not None:
                warm.join()
            if not solo and self.workers != 1 and self.check and n > 1 and self.solos and self.check_ends:
                solo = self._start_solo(parts, digest)
            # A head start: the whole-task agents alone, at the batch's full speed per stream (off by default:
            # it helped neither Qwen3.5 nor Gemma 4)
            until = time.time() + self.head
            while solo and time.time() < until and not self.won.is_set() and any(t.is_alive() for t in solo):
                self.status(self.agents)
                time.sleep(0.5)
            # 1. the parts that need nothing, k versions each, at once (a part that got none: as it is)
            t1 = time.time()
            cur = self._current(parts)
            # (a plan of one part, and whole-task agents that started before it was known: they are versions of it)
            vers = self._versions(parts, code, max(1, self.k - len(solo)) if n == 1 else self.k,
                                  lambda i, v: worker_prompt(self.task, parts, i, digest, self.check, shared=False), "w")
            options = [(vers.get(i) or [cur[i]]) + self._proposed.get(i, []) for i in code]
            if self.check and not self.won.is_set():
                ok, out = self._pick([parts[i] for i in code], options, None)
            elif not self.check:
                for o in options:
                    self._stage(o[0])
            # 2. the parts that build on them (tests), in copies with that code
            if later and not self.won.is_set():
                self._failing = None  # (the tests' agents write the tests whose failures would be counted)
                vers = self._versions(parts, later, self._more(2),
                                      lambda i, v: worker_prompt(self.task, parts, i, digest, self.check, self.root, shared=False, split=True),
                                      "t", stage=lambda i: built_on(parts, i, self.root))
                cur = self._current(parts)
                # the part as it is first, unless that passes anyway: then the new tests the task asked for came last
                options = [([cur[i]] + vers.get(i, []) if self.check_ends else vers.get(i, []) + [cur[i]])
                           if i in later else [cur[i]] + self._proposed.get(i, []) for i in range(n)]
                if self.check:
                    ok, out = self._pick(parts, options, None)
                else:
                    for i in later:
                        if vers.get(i):
                            self._stage(vers[i][0])
            self.report["workers_s"] = round(time.time() - t1, 1)
            if not self.check:  # no check given: the tests the parts wrote are one now, for the repairs
                from .solve import detect_check

                found = detect_check(self.root)
                if found:
                    self.check = re.sub(r"\s-x\b", "", found)
                    self.report["check"] = self.check
                    self.log(f"check: {self.check} (the tests the parts wrote)")
            if self.check and out is None and not self.won.is_set():
                ok, out = run_check(self.check, self.root, keep=8000, brief=True)[:2]
            if self.check:
                checks.append({"ok": ok, "tail": (out or "")[-600:]})
            # 3. repairs: fresh agents for the parts at fault, at once; the check picks. ``rounds``
            # rounds, and up to two more while each round makes progress: fewer failed tests, or as many
            # but another failure (the tests fixed, then the code they found wrong: a run that stopped
            # there had just blamed the code for the first time)
            better, last = False, None
            for r in range(self.rounds + 2):
                if ok or not self.check or self.won.is_set() or (r >= self.rounds and not better):
                    break
                t2 = time.time()
                cur = self._current(parts)
                code_parts = [i for i, p in enumerate(parts) if not all(_is_test(f) for f in p["files"])]
                todo = _blame(out, parts, cur) or code_parts or list(range(n))
                users: Dict[int, List[str]] = {}
                if last is not None and set(todo) == set(last[0]) and _key(out) == last[1]:
                    # the same parts at fault, failing the same way after a round on them: the cause may be in
                    # the code they use (an Inventory that never loaded its file failed only through cli.py)
                    for i in todo:
                        for j in _uses(parts, cur, i):
                            if j not in todo:
                                users.setdefault(j, []).extend(parts[i]["files"])
                last = (list(todo), _key(out))
                todo = todo + list(users)
                # a part whose file the last stage's agents tried to change (and the check did not pass with their
                # change alone): they saw the cause there, where the output names only their own files
                tried = {j: f for j, f in self._proposers.items() if j not in todo}
                todo = todo + list(tried)
                fail_out = out
                self._failing = _count(out)
                round_text = failing(parts, self.check, fail_out, self.root)
                if solo:  # the run has whole-task agents: one that ended is started again, from the project as it is
                    solo += self._renew_solo(parts, r + 1, round_text)
                vers = self._versions(parts, todo, self._more(1),
                                      lambda i, v: fixer_prompt(self.task, parts, i, digest, self.check, fail_out, self.root, todo,
                                                                users.get(i), shared=False, split=True, tried=tried.get(i)),
                                      f"f{r + 1}.", stage=lambda i: round_text)
                options = [[cur[i]] + vers.get(i, []) + self._proposed.get(i, []) for i in range(n)]
                ok, out = self._pick(parts, options, out)
                better = _progress(out, fail_out)
                checks.append({"ok": ok, "tail": out[-600:]})
                fixes.append({"parts": todo, "wall_s": round(time.time() - t2, 1)})
                self.log(f"repair {r + 1}: parts {todo}, {time.time() - t2:.0f}s, check {'passes' if ok else 'fails'}")
            if solo:
                if not ok:  # the parts failed: the race goes on until a whole-task agent passes or stops
                    while not self.won.is_set() and any(t.is_alive() for t in solo):
                        self.status(self.agents)
                        time.sleep(0.5)
                for a in self.solo:
                    a.stop.set()
                if not ok and self.won.is_set():
                    won = self._take_solo()
                    if won is not None:
                        ok, out = True, won
                        checks.append({"ok": True, "tail": won[-600:], "by": self.report.get("won_by")})
                for t in solo:  # daemons, stopped: a request in flight is not waited for
                    t.join(timeout=2)
            self._finish(ok)
            finished = True
        finally:
            if not finished and self.touched and self.root != self.project:  # stopped or crashed: the work so far kept
                try:
                    self._keep()
                except Exception:  # noqa: BLE001
                    pass
            for d in self._copies:
                shutil.rmtree(d, ignore_errors=True)
        self.report.update(passed=ok if self.check else None, wall_s=round(time.time() - t0, 1), checks=checks, repairs=fixes,
                           agents=[{"name": a.name, "files": list(a.owns) if not isinstance(a.owns, _AnyFile) else ["*"],
                                    "steps": a.steps, "tokens": a.tokens, "wrote": a.wrote, "summary": a.summary, "error": a.error,
                                    "start_s": round(a.t0 - t0, 1) if a.t0 else None, "wall_s": round(a.t1 - a.t0, 1) if a.t1 and a.t0 else None,
                                    "verified": a.verified, "trace": a.trace}
                                   for a in self.agents],
                           most_at_once=_most_at_once(self.agents))
        return self.report

    def _finish(self, ok: bool) -> None:
        """The run's files into the project when its check passes, or when it had none; else the
        staging copy's files are kept (``keep_dir``) and the project is left as it was. A file that
        changed in the project while the run worked is not overwritten (it is kept instead). The
        files are written under temporary names first and then renamed, so the project gets all of
        them or, but for a crash between two renames, none."""
        import hashlib
        import os

        if self.check and not ok:  # (a check found during the run counts too: its tests failed, and the run wrote anyway)
            self.report["changed"] = []
            self._keep()
            return
        todo, skipped, links = [], [], []
        for f in sorted(self.touched):
            src, dst = self.root / f, self.project / f
            if not src.is_file():
                continue
            if dst.is_symlink() or src.is_symlink():  # (its bytes are another file's: not the run's to write)
                links.append(f)
                continue
            data = src.read_bytes()
            now = hashlib.sha1(dst.read_bytes()).hexdigest() if dst.is_file() else None
            if now == hashlib.sha1(data).hexdigest():
                continue
            if now != self._start.get(f):  # edited (or created) in the project during the run
                skipped.append(f)
                continue
            todo.append((f, data))
        if skipped or links:
            # all or nothing: the files that could be written, without the others, were a project nobody checked
            # (a run that wrote one of two files it changed together left the project failing, and said it passed)
            self.report["changed"] = []
            self.report["skipped"], self.report["links"] = skipped, links
            self._keep()
            return
        if not self.check and todo:  # nothing checked the run: what it overwrites is kept first
            self._keep([f for f, _ in todo if (self.project / f).is_file()], src=self.project, tag="before")
        top = self.project.resolve()
        tmps = []
        try:
            for f, data in todo:
                dst = (self.project / f).resolve()
                if top not in dst.parents:
                    raise ValueError(f"refusing to write {f}: it is outside the project")
                dst.parent.mkdir(parents=True, exist_ok=True)
                tmp = dst.with_name(f".{dst.name}.locals-{os.getpid()}")
                tmp.write_bytes(data)
                # the project file's own mode, or for a new file the run's (a script it made executable stays so)
                os.chmod(tmp, (dst if dst.exists() else self.root / f).stat().st_mode & 0o777)
                tmps.append((tmp, dst))
            stops: List[int] = []
            let_in = _hold_stops(stops)
            try:
                for tmp, dst in tmps:
                    os.replace(tmp, dst)
                tmps = []
            finally:
                let_in()
        finally:
            for tmp, _ in tmps:
                tmp.unlink(missing_ok=True)
        self.report["changed"] = [f for f, _ in todo]
        if stops:  # the stop, now that the project has all of the run's files
            raise KeyboardInterrupt

    def _keep(self, only=None, src: Optional[Path] = None, tag: str = "") -> None:
        """The staging copy's files (those the run wrote, or ``only``; from ``src`` if given) into ``keep_dir``."""
        import shutil

        names = sorted(only if only is not None else self.touched)
        if self.keep_dir is None or not names:
            return
        src = src or self.root
        dst = Path(self.keep_dir) / time.strftime(f"{self.project.name}-%Y%m%d-%H%M%S") / tag
        for f in names:
            if (src / f).is_file():
                (dst / f).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src / f, dst / f)
        self.report["before" if tag == "before" else "kept"] = str(dst)


class _AnyFile(list):
    """Owns every file (a task without named files, or the single-agent baseline without names)."""

    def __contains__(self, item) -> bool:  # noqa: D105
        return True


def _most_at_once(agents: List[Agent]) -> int:
    ev = sorted([(a.t0, 1) for a in agents if a.t0] + [(a.t1, -1) for a in agents if a.t1], key=lambda e: (e[0], e[1]))
    cur = best = 0
    for _, d in ev:
        cur += d
        best = max(best, cur)
    return best


def cmd_run(args) -> None:
    """locals run: the harness from the command line, with a live line of the agents' states."""
    import sys

    from . import app
    from .solve import detect_check

    root = app.project_folder(args.dir, "run")
    if args.check:  # before the model loads and the agents start: a check that cannot run would fail them all
        from .solve import check_cannot_run

        why = check_cannot_run(args.check, root)
        if why:
            sys.exit(f"locals run: {why}")
    app.fetch_model(args.model)
    app.ensure_server(args)
    app.remember(model=args.model, port=args.port)
    check = args.check or detect_check(root)
    if check and not args.check:  # every failure, not the first: the fixers of all the parts at fault work at once
        check = re.sub(r"\s-x\b", "", check)
    model = f"{getattr(args, 'engine', None) or 'locals'}/{app.model_short(args.model)}"
    t0 = time.time()
    last = [""]
    rows = {"n": "?", "at": 0.0}
    tty = sys.stdout.isatty()

    def status(agents):
        """One line, redrawn: the time, how many agents work, are done or failed, the working ones with their
        steps, and the server's batch. It listed every agent of the run (30 and more), wrapped, and filled the
        terminal with half lines; /stats was asked twice a second."""
        if time.time() - rows["at"] > 2:
            try:
                rows["n"] = len(app.get_json(app.base_url(args.port) + "/stats", timeout=2)["active"])
            except Exception:  # noqa: BLE001
                rows["n"] = "?"
            rows["at"] = time.time()
        working = [a for a in agents if a.state == "working"]
        done = sum(a.state == "done" for a in agents)
        failed = sum(a.state == "failed" for a in agents)
        head = f"  {time.time() - t0:4.0f}s  {len(working)} working, {done} done" + (f", {failed} failed" if failed else "")
        tail = f"  | batch {rows['n']} rows"
        names = "  " + " ".join(f"{a.name}:{a.steps}" for a in working)
        width = shutil.get_terminal_size((100, 20)).columns - 1
        if len(head) + len(names) + len(tail) > width:
            names = names[: max(0, width - len(head) - len(tail) - 3)] + "..."
        line = head + names + tail
        if line != last[0] and tty:
            print("\r\x1b[2K" + line, end="", flush=True)
            last[0] = line

    print(f"locals run in {root}\n  model {model}; check: {check or 'none (the workers check their own parts)'}", flush=True)
    if check and str(root) in check:
        print(f"  note: the check names the project's folder; the agents work in copies of it, so it should use paths "
              f"relative to the project (it runs from the project's folder)", flush=True)
    run = Run(args.task, root, app.base_url(args.port), model, check, max_parts=args.parts, workers=args.workers,
              rounds=args.rounds, max_steps=args.steps, log=lambda m: print("\n  " + m, flush=True), status=status,
              versions=args.versions, race=getattr(args, "race", 2), head=getattr(args, "head", 0),
              keep_dir=app.LOCALS_DIR / "runs", at_once=getattr(args, "at_once", 6))
    import signal

    def _ended(sig, frame):  # a closed terminal or a kill: the same cleanup as Ctrl-C (copies removed, work kept)
        raise KeyboardInterrupt

    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, _ended)
    try:
        report = run.go()
    except KeyboardInterrupt:
        if run.report.get("changed"):
            sys.exit(f"\n  stopped once the run's files were written ({len(run.report['changed'])} changed): "
                     + ", ".join(run.report["changed"])[:300])
        kept = run.report.get("kept")
        sys.exit("\n  stopped; the project was not changed" + (f"; the work so far is in {kept}" if kept else ""))
    except Exception as e:  # noqa: BLE001
        if args.report:
            Path(args.report).write_text(json.dumps({**run.report, "error": f"{type(e).__name__}: {e}"}, indent=1))
        sys.exit(f"\n  locals run failed: {type(e).__name__}: {e}\n  the project was not changed")
    print()
    for a in report["agents"]:
        print(f"  {a['name']:6s} {', '.join(a['files'])[:50]:50s} {a['steps']:2d} steps {a['wall_s'] or 0:6.1f}s  {a['summary'][:70]}"
              + (f"  ERROR {a['error'][:60]}" if a["error"] else ""))
    verdict = {True: "the check passes", False: "the check FAILS", None: "no check"}[report["passed"]]
    print(f"\n  {verdict}; {report['wall_s']:.0f}s in all, {len(report['agents'])} agents, {report['most_at_once']} at once at most")
    if report.get("won_by"):
        print(f"  the whole-task agent {report['won_by']} passed the check before the parts did")
    if report.get("changed"):
        print(f"  written into the project: {', '.join(report['changed'])}")
        if report.get("before"):
            print(f"  nothing checked this run: the files it overwrote are kept as they were in {report['before']}")
    if report.get("skipped") or report.get("links"):
        why = (f"changed in the project during the run: {', '.join(report['skipped'])}" if report.get("skipped") else
               f"links in the project or the run: {', '.join(report['links'])}")
        print(f"  nothing was written (the run writes all of its files or none): {why}; the run's files are in "
              f"{report.get('kept')}")
    elif report.get("kept") and not report.get("changed"):
        print(f"  the project was not changed; the best attempt's files are in {report['kept']}")
    said = next((a for a in report["agents"] if a["summary"].strip() and (a["files"] == ["*"] or not a["files"])), None)
    if said and not report.get("changed"):  # a question ("which function parses dates?"): the answer is what the agents said
        print(f"\n  {said['name']} said:\n    " + said["summary"].strip()[:1500].replace("\n", "\n    "))
    if args.report:
        Path(args.report).write_text(json.dumps(report, indent=1))
    sys.exit(1 if report["passed"] is False else 2 if report.get("skipped") or report.get("links") else 0)
