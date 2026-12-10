"""locals run's harness without a model: the agents' replies are scripted."""

import json
from pathlib import Path
import threading
import time

from locals import harness


def _reply(name, **args):
    return {"choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [
        {"id": f"c{name}{len(json.dumps(args))}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}}],
        "usage": {"completion_tokens": 5}}


def _own(body):
    """An agent's own first message: after the run's shared exchange (harness.team_messages) where it has one."""
    m, i = body["messages"], 1
    while len(m) > i + 2 and m[i + 1] == {"role": "assistant", "content": harness.ACK}:
        i += 2  # (the run's shared exchange, then a stage's)
    return m[i]["content"]


def _script(monkeypatch, by_agent):
    """by_agent: a function (the agent's last user prompt, step) -> reply."""
    lock = threading.Lock()
    steps = {}

    def chat(base_url, body, timeout=900, stop=None):
        key = _own(body) + str(body.get("temperature"))  # one agent: its prompt and its temperature
        with lock:
            steps[key] = steps.get(key, 0) + 1
            k = steps[key]
        return by_agent(body, k)

    monkeypatch.setattr(harness, "_chat", chat)


def test_an_agent_writes_only_its_files_and_finishes(tmp_path, monkeypatch):
    def agent(body, k):
        return [_reply("write_file", path="b.py", content="B = 1"), _reply("write_file", path="a.py", content="A = 2"),
                _reply("finish", summary="wrote a")][k - 1]

    _script(monkeypatch, agent)
    a = harness.Agent("w0", tmp_path, "http://x", "m", ["a.py"], "write a.py").run()
    assert (tmp_path / "a.py").read_text() == "A = 2\n" and not (tmp_path / "b.py").exists()
    assert a.summary == "wrote a" and a.wrote == ["a.py"] and "not one of your files" in a.messages[3]["content"]


def test_finish_is_refused_while_the_check_blames_the_part(tmp_path, monkeypatch):
    def agent(body, k):
        return [_reply("write_file", path="a.py", content="A = 1"), _reply("finish", summary="done"),
                _reply("write_file", path="a.py", content="A = 2"), _reply("finish", summary="fixed")][k - 1]

    _script(monkeypatch, agent)
    parts = [{"title": "a", "files": ["a.py"], "instructions": "", "needs": []}]
    verify = harness.part_verifier(tmp_path, "python3 -c 'import a; assert a.A == 2, \"a.py: A is wrong\"'", parts, 0)
    a = harness.Agent("w0", tmp_path, "http://x", "m", ["a.py"], "write a.py", verify=verify).run()
    assert a.refused == 1 and a.summary == "fixed" and (tmp_path / "a.py").read_text() == "A = 2\n"
    assert any("finish refused" in t for t in a.trace)


def test_a_stuck_agent_ends(tmp_path, monkeypatch):
    def agent(body, k):  # the server's loop guard answered without a call, twice
        return {"choices": [{"message": {"role": "assistant", "content": "The run call above was already made"}}], "usage": {}}

    _script(monkeypatch, agent)
    a = harness.Agent("w0", tmp_path, "http://x", "m", ["a.py"], "x", max_steps=10).run()
    assert a.steps == 2 and a.trace[-1] == "no call: stuck, ended"


def test_versions_in_copies_and_the_check_picks(tmp_path, monkeypatch):
    """Two agents per part, each in its own copy; the project gets the combination that passes."""
    (tmp_path / "p").mkdir()
    root = tmp_path / "p"

    def agent(body, k):
        prompt = _own(body)
        mine = "a.py" if "Your files: a.py" in prompt else "b.py"
        good = body.get("temperature") is not None  # the second version of each part is the right one
        value = {"a.py": "A = 1" if good else "A = 0", "b.py": "B = 2" if good else "B = 0"}[mine]
        return [_reply("write_file", path=mine, content=value), _reply("finish", summary="ok")][min(k, 2) - 1]

    _script(monkeypatch, agent)
    run = harness.Run("Write a.py (A = 1) and b.py (B = 2).", root, "http://x", "m",
                      "python3 -c 'import a, b; assert a.A == 1 and b.B == 2'", log=lambda m: None)
    run.k, run.solos = 2, 0
    report = run.go()
    assert report["passed"] and (root / "a.py").read_text() == "A = 1\n" and (root / "b.py").read_text() == "B = 2\n"
    assert report["most_at_once"] == 4  # two parts x two versions, all at once
    assert not run._copies or not any(d.exists() for d in run._copies)  # the copies are gone


def test_a_write_gets_the_checks_word_and_a_pass_stops_the_others(tmp_path, monkeypatch):
    """After each write the check runs in the agent's copy; the first copy that passes stops every agent."""
    (tmp_path / "p").mkdir()
    root = tmp_path / "p"

    def agent(body, k):
        good = body.get("temperature") is not None
        if not good:  # the first version reads forever (a step takes a while); it is stopped when the other passes
            time.sleep(0.05)
            return _reply("list_files", path=".")
        return [_reply("write_file", path="a.py", content="A = 0"), _reply("write_file", path="a.py", content="A = 1"),
                _reply("finish", summary="done")][min(k, 3) - 1]

    _script(monkeypatch, agent)
    run = harness.Run("Write a.py (A = 1).", root, "http://x", "m",
                      "python3 -c 'import a; assert a.A == 1, \"a.py: A is wrong\"'", log=lambda m: None, max_steps=40)
    run.k = 2
    report = run.go()
    assert report["passed"] and (root / "a.py").read_text() == "A = 1\n"
    good = next(a for a in run.agents if a.temperature is not None)
    assert good.verified and any("still fails in your part" in m.get("content", "") for m in good.messages if m["role"] == "tool")
    assert all(a.steps < 40 for a in run.agents)  # stopped, not run out


def test_edit_file_changes_one_exact_piece(tmp_path, monkeypatch):
    (tmp_path / "a.py").write_text("A = 1\nB = 1\n")

    def agent(body, k):
        return [_reply("edit_file", path="a.py", old="= 1", new="= 2"), _reply("edit_file", path="a.py", old="B = 1", new="B = 2"),
                _reply("finish", summary="ok")][k - 1]

    _script(monkeypatch, agent)
    a = harness.Agent("w0", tmp_path, "http://x", "m", ["a.py"], "fix b").run()
    assert (tmp_path / "a.py").read_text() == "A = 1\nB = 2\n" and "2 times" in a.messages[3]["content"]


def test_a_whole_task_agent_races_the_parts_and_wins(tmp_path, monkeypatch):
    """The whole-task agent (both files its own) passes first; the parts stop and its files are taken."""
    (tmp_path / "p").mkdir()
    root = tmp_path / "p"

    def agent(body, k):
        prompt = _own(body)
        if "Your files: a.py, b.py" in prompt:
            return [_reply("write_file", path="a.py", content="A = 1"), _reply("write_file", path="b.py", content="B = 2"),
                    _reply("finish", summary="both")][min(k, 3) - 1]
        time.sleep(0.05)  # the parts' agents are slow and never right
        return _reply("list_files", path=".")

    _script(monkeypatch, agent)
    run = harness.Run("Write a.py (A = 1) and b.py (B = 2).", root, "http://x", "m",
                      "python3 -c 'import a, b; assert a.A == 1 and b.B == 2'", log=lambda m: None, max_steps=40)
    report = run.go()
    assert report["passed"] and report["won_by"].startswith("s")
    assert (root / "a.py").read_text() == "A = 1\n" and (root / "b.py").read_text() == "B = 2\n"
    assert all(a.steps < 40 for a in run.agents)


def test_edit_file_forgives_whitespace_once():
    text = "def f():\n    return 1\n\n\ndef g():\n    return 2\n"
    assert harness._loose_replace(text, "def g():\n  return 2  ", "def g():\n    return 3") == \
        "def f():\n    return 1\n\n\ndef g():\n    return 3\n"
    assert harness._loose_replace(text, "return", "x") is None  # whole lines only
    assert harness._loose_replace(text, "def h():", "x") is None


def test_edit_file_forgives_blank_lines_and_keeps_indentation():
    text = "def f(x):\n    if x:\n\n        return 1\n    return 2\n"
    # the blank line left out and the indentation lost, in old and new alike
    assert harness._loose_replace(text, "if x:\nreturn 1", "if x > 0:\n    return 10") == \
        "def f(x):\n    if x > 0:\n        return 10\n    return 2\n"
    # indented too far, by the same amount in old and new
    assert harness._loose_replace(text, "            return 1\n        return 2", "            return 11\n        return 22") == \
        "def f(x):\n    if x:\n\n        return 11\n    return 22\n"
    assert harness._loose_replace("a = 1\n\nb = 2\nx\na = 1\n\nb = 2\n", "a = 1\nb = 2", "c") is None  # twice: ambiguous


def test_a_missed_edit_shows_the_closest_lines(tmp_path, monkeypatch):
    (tmp_path / "a.py").write_text("import re\n\n\ndef count(text):\n    parts = re.split(r'[.!?]', text)\n    return len(parts)\n")

    def agent(body, k):
        return [_reply("edit_file", path="a.py", old="parts = text.split('.')\nreturn len(parts)", new="x"),
                _reply("finish", summary="ok")][k - 1]

    _script(monkeypatch, agent)
    a = harness.Agent("w0", tmp_path, "http://x", "m", ["a.py"], "fix").run()
    said = a.messages[3]["content"]
    assert "not in a.py" in said and "parts = re.split(r'[.!?]', text)" in said and "return len(parts)" in said
    assert "import re" not in said  # the region, not the whole file


def test_a_lone_files_path_may_be_left_out(tmp_path, monkeypatch):
    (tmp_path / "a.py").write_text("A = 1\n")

    def agent(body, k):
        return [_reply("edit_file", old="A = 1", new="A = 2"), _reply("finish", summary="ok")][k - 1]

    _script(monkeypatch, agent)
    harness.Agent("w0", tmp_path, "http://x", "m", ["a.py"], "fix a").run()
    assert (tmp_path / "a.py").read_text() == "A = 2\n"


def test_a_failing_run_leaves_the_project_as_it_was(tmp_path, monkeypatch):
    """The agents' work goes to the project only when the check passes; else it is kept aside."""
    (tmp_path / "p").mkdir()
    root = tmp_path / "p"
    (root / "a.py").write_text("A = 0  # the user's own\n")

    def agent(body, k):
        return [_reply("write_file", path="a.py", content="A = 5"), _reply("finish", summary="done")][min(k, 2) - 1]

    _script(monkeypatch, agent)
    run = harness.Run("Fix a.py (A = 1).", root, "http://x", "m", "python3 -c 'import a; assert a.A == 1, \"a.py: A\"'",
                      log=lambda m: None, keep_dir=tmp_path / "kept", rounds=0)
    run.solos = 0
    report = run.go()
    assert report["passed"] is False and report["changed"] == []
    assert (root / "a.py").read_text() == "A = 0  # the user's own\n"
    assert (Path(report["kept"]) / "a.py").read_text() == "A = 5\n"
    assert not any(d.exists() for d in run._copies)


def test_the_tests_that_exist_are_the_check_not_a_part(tmp_path):
    (tmp_path / "test_inv.py").write_text("x = 1\n")
    run = harness.Run("fix inv.py so that test_inv.py passes", tmp_path, "http://x", "m", "python3 -m pytest -q", log=lambda m: None)
    parts = run._owned([{"title": "inv", "files": ["inv.py"], "instructions": "", "needs": []},
                        {"title": "tests", "files": ["test_inv.py"], "instructions": "", "needs": []},
                        {"title": "again", "files": ["inv.py", "new.py"], "instructions": "", "needs": []}])
    assert [p["files"] for p in parts] == [["inv.py"], ["new.py"]] and run.report["tests_kept"] == ["test_inv.py"]
    run = harness.Run("update the tests in test_inv.py", tmp_path, "http://x", "m", "python3 -m pytest -q", log=lambda m: None)
    assert run._owned([{"title": "t", "files": ["test_inv.py"], "instructions": "", "needs": []}])[0]["files"] == ["test_inv.py"]


def test_paths_an_agent_gives():
    assert harness._rel("./.env") == ".env" and harness._rel(".github/x.yml") == ".github/x.yml"
    assert harness._rel("./") == "" and harness._rel("a/b/") == "a/b"
    assert harness._rel("/etc/passwd") is None and harness._rel("../x") is None and harness._rel("a/../../x") is None


def test_a_task_without_files_is_one_part(tmp_path, monkeypatch):
    monkeypatch.setattr(harness, "make_plan", lambda *a, **k: [])
    run = harness.Run("do something", tmp_path, "http://x", "m", None, log=lambda m: None)
    parts = run.plan()
    assert len(parts) == 1 and parts[0]["files"] == []


def test_a_check_that_ran_no_tests_fails(tmp_path):
    from locals.solve import run_check

    ok, out, _ = run_check("echo 'Ran 0 tests in 0.000s'; echo OK", tmp_path)
    assert not ok and "ran no tests" in out
    ok, _, _ = run_check("sleep 5", tmp_path, timeout=0.5)
    assert not ok


def test_a_file_edited_during_the_run_is_not_overwritten(tmp_path, monkeypatch):
    (tmp_path / "p").mkdir()
    root = tmp_path / "p"
    (root / "a.py").write_text("A = 0\n")

    def agent(body, k):
        if k == 1:
            (root / "a.py").write_text("A = 0  # the user's edit, meanwhile\n")
        return [_reply("write_file", path="a.py", content="A = 1"), _reply("finish", summary="done")][min(k, 2) - 1]

    _script(monkeypatch, agent)
    run = harness.Run("Fix a.py (A = 1).", root, "http://x", "m", None, log=lambda m: None, keep_dir=tmp_path / "kept")
    run.solos = 0
    report = run.go()
    assert (root / "a.py").read_text() == "A = 0  # the user's edit, meanwhile\n"
    assert report["skipped"] == ["a.py"] and (Path(report["kept"]) / "a.py").read_text() == "A = 1\n"


def test_the_tests_that_are_the_check_are_out_of_reach_of_every_agent(tmp_path, monkeypatch):
    (tmp_path / "test_a.py").write_text("x = 1\n")
    a = harness.Agent("s0", tmp_path, "http://x", "m", harness._AnyFile(), "x", readonly={"test_a.py"})
    assert "tests the check runs" in a._tool("write_file", {"path": "test_a.py", "content": "pass"})
    assert (tmp_path / "test_a.py").read_text() == "x = 1\n"


def test_which_tasks_ask_for_tests():
    from locals.plan import asks_test_changes as asks

    assert asks("3. Tests for both functions in tests/test_counting.py.") and asks("Update test_api.py")
    assert asks("write inventory.py, cli.py and test_inventory.py") and asks("add tests for parse() and make them pass")
    assert not asks("fix the failing tests") and not asks("Make the tests for parse() pass")
    assert not asks("fix inventory.py so that test_inventory.py passes")
    # a file's name between "so that" and "pass" is not the sentence's end (its agents owned the tests they had to pass)
    assert not asks("fix textstats.py and intervals.py so that the tests in test_all.py pass: words() must skip empty words")
    assert asks("Get the build green. Then tests for the parser in test_parser.py are wanted")
    assert asks("Rename the function calc_area to area_of everywhere in this project: its definition, the imports, "
                "the calls and the tests. Then run the tests")


def test_a_fixer_is_shown_its_own_failures(tmp_path):
    (tmp_path / "toolkit").mkdir()
    (tmp_path / "toolkit" / "dates.py").write_text("def days_between(a, b):\n    return 1\n")
    (tmp_path / "toolkit" / "files.py").write_text("def count_lines(path):\n    return 3\n")
    out = ('Traceback (most recent call last):\n  File "./tests/test_toolkit.py", line 52, in test_count_lines\n'
           "    self.assertEqual(files.count_lines(p), 4)\nAssertionError: 3 != 4\n\nFAILED (failures=1)\n"
           "FAIL more cases: toolkit/dates.py: dates.days_between('2024-02-28', '2024-03-01') is 1, expected 2\n"
           "FAIL more cases: toolkit/files.py: files.count_lines(CFG) is 2, expected 3\n2 failed, 22 passed\n")
    parts = [{"title": "dates", "files": ["toolkit/dates.py"], "needs": [], "instructions": ""},
             {"title": "files", "files": ["toolkit/files.py"], "needs": [], "instructions": ""}]
    dates = harness.fixer_prompt("t", parts, 0, "", "check", out, tmp_path, [0, 1])
    mine = dates.split("What fails in your files (from the output above):\n")[1]
    assert "days_between('2024-02-28'" in mine and "count_lines" not in mine.split("\n\n")[0]
    files = harness.fixer_prompt("t", parts, 1, "", "check", out, tmp_path, [0, 1])
    mine = files.split("What fails in your files (from the output above):\n")[1].split("\n\n")[0]
    assert 'File "./tests/test_toolkit.py", line 52' in mine and "AssertionError: 3 != 4" in mine
    assert "count_lines(CFG) is 2" in mine and "days_between" not in mine


def test_what_the_code_writes_when_run_comes_with_it(tmp_path, monkeypatch):
    """report.py writes report.json, as the task says, when the agent runs it: the file comes with the
    agent's version into the project (the check passed in the agent's copy, and failed without it)."""
    root = tmp_path / "p"
    root.mkdir()
    (root / "sales.csv").write_text("region,units\nNorth,3\n")
    code = "import json\njson.dump({'units': 3}, open('report.json', 'w'))\n"

    def agent(body, k):
        return [_reply("write_file", path="report.py", content=code), _reply("run", command="python3 report.py"),
                _reply("finish", summary="done")][min(k, 3) - 1]

    _script(monkeypatch, agent)
    run = harness.Run("Write report.py that reads sales.csv and writes report.json with the units. Run it.", root, "http://x",
                      "m", "python3 -c 'import json; assert json.load(open(\"report.json\")) == {\"units\": 3}, \"report.json\"'",
                      log=lambda m: None, race=0)
    report = run.go()
    assert report["passed"] and json.loads((root / "report.json").read_text()) == {"units": 3}
    assert (root / "sales.csv").read_text() == "region,units\nNorth,3\n"


def test_a_round_that_changes_the_failure_is_progress():
    from locals.harness import _progress

    ties = "FAIL: test_top_words (tests.test_counting.TestCounting)\nAssertionError: [('banana', 2)] != [('the', 2)]\n1 failed, 7 passed"
    code = "FAIL: test_sentence_count (tests.test_counting.TestCounting)\nAssertionError: 1 != 2\n1 failed, 7 passed"
    assert _progress(code, ties)  # the tests were fixed and found the code wrong: one more round
    assert not _progress(ties.replace("2)]", "3)]"), ties)  # the same failure, other values: stuck
    assert _progress("0 failed, 8 passed", code) and not _progress("2 failed, 6 passed", code)


def test_a_stuck_repair_reaches_the_code_the_failing_part_uses(tmp_path):
    from locals.harness import _uses

    parts = [{"title": "inventory", "files": ["inventory.py"], "needs": [], "instructions": ""},
             {"title": "cli", "files": ["cli.py"], "needs": [], "instructions": ""},
             {"title": "tests", "files": ["test_inventory.py"], "needs": [0, 1], "instructions": ""}]
    cur = [{"inventory.py": "import json\n"}, {"cli.py": "import sys\nfrom inventory import Inventory\n"},
           {"test_inventory.py": "from inventory import Inventory\n"}]
    assert _uses(parts, cur, 1) == [0] and _uses(parts, cur, 0) == []
    pkg = [{"files": ["textstats/counting.py"]}, {"files": ["textstats/cli.py"]}]
    for imp in ("from . import counting", "from .counting import top_words", "from textstats.counting import top_words",
                "import textstats.counting"):
        assert _uses(pkg, [{"textstats/counting.py": ""}, {"textstats/cli.py": imp + "\n"}], 1) == [0], imp
    (tmp_path / "inventory.py").write_text("class Inventory:\n    pass\n")
    said = harness.fixer_prompt("t", parts, 0, "", "check", "FAIL cli.py: count apple printed 0", tmp_path, [1, 0], ["cli.py"])
    assert "What fails shows in cli.py, which uses your files" in said
    assert "which uses your files" not in harness.fixer_prompt("t", parts, 1, "", "check", "FAIL cli.py", tmp_path, [1])


def test_agent_commands_write_only_in_their_copy(tmp_path):
    import os
    import shutil

    import pytest

    from locals.solve import run_shell

    if not shutil.which("sandbox-exec"):
        pytest.skip("no sandbox-exec (not macOS)")
    outside = Path.home() / f".locals-sandbox-test-{os.getpid()}"
    try:
        code, out = run_shell(f"echo a > inside.txt; echo b > {outside}; python3 -c \"import tempfile; "
                              f"open(tempfile.mkdtemp() + '/x', 'w').write('1'); print('tmp ok')\"", tmp_path, 30, confine=tmp_path)
        assert (tmp_path / "inside.txt").read_text() == "a\n" and "tmp ok" in out
        assert not outside.exists() and "Operation not permitted" in out
    finally:
        outside.unlink(missing_ok=True)
    code, out = run_shell(f"echo b > {outside}", tmp_path, 30)  # the check, the user's own command: not confined
    assert outside.exists()
    outside.unlink()


def test_a_check_that_passes_before_the_run_does_not_end_it(tmp_path, monkeypatch):
    """A feature added to a project whose tests pass: every first write "passed" the check, every agent stopped
    there, and the first drafts were written into the project. A check that passed before any change guards
    the result; the agents finish their parts, and no whole-task agent wins by a pass."""
    root = tmp_path / "p"
    root.mkdir()

    def agent(body, k):
        prompt = _own(body)
        f, v = ("a.py", "A") if "a.py" in prompt.split("Your part")[-1] else ("b.py", "B")
        return [_reply("write_file", path=f, content=f"{v} = 0  # a first draft"), _reply("write_file", path=f, content=f"{v} = 1"),
                _reply("finish", summary="done")][min(k, 3) - 1]

    _script(monkeypatch, agent)
    logged = []
    run = harness.Run("Write a.py (A = 1) and b.py (B = 1).", root, "http://x", "m", "python3 -c pass", log=logged.append,
                      max_steps=10)
    report = run.go()
    assert report["passed_before"] and report["passed"]
    assert (root / "a.py").read_text().strip() == "A = 1" and (root / "b.py").read_text().strip() == "B = 1"
    assert not report.get("won_by") and not run.solo  # the racers would only have "won" with a first draft
    assert any("passes before any change" in m for m in logged)


def test_a_path_from_a_traceback_is_the_agents_own_file(tmp_path):
    """Tracebacks in a copy print /private/var/.../w/inventory.py; an agent that passed such a path on was told
    "no such file". A path inside its own copy is its project-relative file, one outside stays refused, and
    what the agent reads names the project's files, not the copy's folder."""
    root = tmp_path / "w"
    root.mkdir()
    (root / "inventory.py").write_text("X = 1\n")
    a = harness.Agent("w0", root, "http://x", "m", ["inventory.py"], "task")
    assert a._tool("read_file", {"path": str(root / "inventory.py")}) == "X = 1\n"
    assert a._tool("read_file", {"path": str(root.resolve() / "inventory.py")}) == "X = 1\n"
    assert a._tool("read_file", {"path": "/etc/hosts"}).startswith("no such file")
    assert a._tool("write_file", {"path": str(root / "inventory.py"), "content": "X = 2"}).startswith("wrote inventory.py")
    assert a._clean(f'File "{root.resolve()}/inventory.py", line 1') == 'File "inventory.py", line 1'


def test_a_stopped_agents_request_is_closed_not_waited_for():
    """A stopped agent finished its reply first (a long write_file took over a minute) and the stage waited for
    it; its connection is closed instead, which the server takes as a cancel."""
    import pytest
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class Slow(BaseHTTPRequestHandler):
        def do_POST(self):
            time.sleep(5)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, *a):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Slow)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        stop = threading.Event()
        threading.Timer(0.3, stop.set).start()
        t = time.time()
        with pytest.raises(Exception):
            harness._chat(f"http://127.0.0.1:{httpd.server_address[1]}", {"messages": []}, stop=stop)
        assert time.time() - t < 2
    finally:
        httpd.shutdown()


def test_files_changed_together_are_written_together_or_not_at_all(tmp_path, monkeypatch):
    """One of two files the run changed was edited in the project meanwhile: the other used to be written alone,
    a project nobody checked (it failed), and the run said it passed."""
    root = tmp_path / "p"
    root.mkdir()
    (root / "a.py").write_text("A = 0\n")
    (root / "b.py").write_text("B = 0\n")

    def agent(body, k):
        if k == 1:
            (root / "b.py").write_text("B = 0  # the user's edit, meanwhile\n")
        steps = [_reply("write_file", path="a.py", content="A = 1"), _reply("write_file", path="b.py", content="B = 1"),
                 _reply("finish", summary="done")]
        return steps[min(k, 3) - 1]

    _script(monkeypatch, agent)
    run = harness.Run("Set A and B to 1 in a.py and b.py.", root, "http://x", "m", None, log=lambda m: None,
                      keep_dir=tmp_path / "kept")
    run.solos = 0
    report = run.go()
    assert report["changed"] == [] and report["skipped"] == ["b.py"]
    assert (root / "a.py").read_text() == "A = 0\n"  # (not written alone)
    assert (Path(report["kept"]) / "a.py").read_text() == "A = 1\n"


def test_a_run_without_a_check_keeps_what_it_overwrites(tmp_path, monkeypatch):
    root = tmp_path / "p"
    root.mkdir()
    (root / "a.py").write_text("A = 0  # the user's\n")

    def agent(body, k):
        return [_reply("write_file", path="a.py", content="A = 1"), _reply("finish", summary="done")][min(k, 2) - 1]

    _script(monkeypatch, agent)
    run = harness.Run("Set A to 1 in a.py.", root, "http://x", "m", None, log=lambda m: None, keep_dir=tmp_path / "kept")
    run.solos = 0
    report = run.go()
    assert report["changed"] == ["a.py"] and (root / "a.py").read_text() == "A = 1\n"
    assert (Path(report["before"]) / "a.py").read_text() == "A = 0  # the user's\n"  # (nothing checked the run)


def test_an_edit_keeps_the_files_line_endings_and_bytes(tmp_path):
    """A one-line edit made a Windows file's every line \\n, and a Latin-1 é U+FFFD."""
    from locals.solve import read_source, write_source

    p = tmp_path / "menu.py"
    p.write_bytes(b"# -*- coding: latin-1 -*-\r\n# caf\xe9 menu\r\ndef f():\r\n    return 1\r\n")
    text = read_source(p)
    assert "\r" not in text  # (the model sees \n, and its edits match)
    write_source(p, text.replace("return 1", "return 2"))
    assert p.read_bytes() == b"# -*- coding: latin-1 -*-\r\n# caf\xe9 menu\r\ndef f():\r\n    return 2\r\n"
    q = tmp_path / "new.py"
    write_source(q, "x = 1\n")
    assert q.read_bytes() == b"x = 1\n"


def test_a_closed_terminal_ends_a_run_as_ctrl_c_does(tmp_path, monkeypatch):
    """SIGTERM and SIGHUP ran no cleanup: copies stayed, the work was not kept, agents' commands ran on."""
    import argparse
    import os
    import signal

    import pytest

    from locals import app

    root = tmp_path / "p"
    root.mkdir()
    monkeypatch.setattr(app, "fetch_model", lambda m: None)
    monkeypatch.setattr(app, "ensure_server", lambda a: None)

    class Stopped(harness.Run):
        def go(self):
            os.kill(os.getpid(), signal.SIGTERM)
            time.sleep(1)
            raise AssertionError("SIGTERM did not stop the run")

    monkeypatch.setattr(harness, "Run", Stopped)
    with pytest.raises(SystemExit, match="stopped; the project was not changed"):
        harness.cmd_run(argparse.Namespace(task="t", dir=str(root), check=None, model="m", port=8321, parts=2,
                                           workers=2, rounds=0, steps=5, versions=1, report=None))
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, signal.SIG_DFL)


def test_copies_link_nested_environments(tmp_path):
    """A monorepo's packages/web/node_modules was copied for every agent: a link to the project's, as at the top.
    A source package called env (no pyvenv.cfg) is copied."""
    import os
    import shutil

    root = tmp_path / "p"
    (root / "packages" / "web" / "node_modules" / "left-pad").mkdir(parents=True)
    (root / "packages" / "web" / "node_modules" / "left-pad" / "index.js").write_text("x")
    (root / "packages" / "web" / "index.js").write_text("y")
    (root / "packages" / "env").mkdir()
    (root / "packages" / "env" / "m.py").write_text("")
    run = harness.Run("t", root, "http://x", "m", None, log=lambda m: None)
    d = run._copy("t", root)
    nm = d / "packages" / "web" / "node_modules"
    assert nm.is_symlink() and os.path.realpath(nm) == os.path.realpath(root / "packages" / "web" / "node_modules")
    assert (d / "packages" / "web" / "index.js").read_text() == "y" and not (d / "packages" / "env").is_symlink()
    try:
        d2 = run._copy("u", d)  # an agent's copy of the staging copy: the link stays a link
        assert os.path.realpath(d2 / "packages" / "web" / "node_modules") == os.path.realpath(nm)
    finally:
        for c in run._copies:
            shutil.rmtree(c, ignore_errors=True)


def test_an_agents_copy_goes_once_its_files_are_read(tmp_path, monkeypatch):
    """Every agent's copy stayed until the run ended (19 copies of the project for 18 agents)."""
    root = tmp_path / "p"
    root.mkdir()

    def agent(body, k):
        mine = "a.py" if "Your files: a.py" in _own(body) else "b.py"
        return [_reply("write_file", path=mine, content="A = 1" if mine == "a.py" else "B = 2"), _reply("finish", summary="ok")][min(k, 2) - 1]

    _script(monkeypatch, agent)
    run = harness.Run("Write a.py (A = 1) and b.py (B = 2).", root, "http://x", "m",
                      "python3 -c 'import a, b; assert a.A == 1 and b.B == 2'", log=lambda m: None)
    run.k, run.solos = 2, 0
    left = []
    versions = run._versions

    def spy(*a, **k):
        out = versions(*a, **k)
        left.append([d for d in run._copies if d.exists()])
        return out

    monkeypatch.setattr(run, "_versions", spy)
    assert run.go()["passed"]
    assert left and all(len(x) == 1 for x in left)  # the staging copy only


def test_a_stop_while_the_files_are_renamed_waits_for_the_last(tmp_path, monkeypatch):
    """Ctrl-C between two renames of the final write left one file written and said the project was not changed."""
    import os
    import shutil
    import signal

    import pytest

    from locals.solve import manifest

    root = tmp_path / "p"
    root.mkdir()
    (root / "a.py").write_text("A = 0\n")
    (root / "b.py").write_text("B = 0\n")
    run = harness.Run("t", root, "http://x", "m", "true", log=lambda m: None)
    run._start = manifest(root)
    run.root = run._copy("stage", root)
    (run.root / "a.py").write_text("A = 1\n")
    (run.root / "b.py").write_text("B = 1\n")
    run.touched = {"a.py", "b.py"}
    real, sent, before = os.replace, [], signal.getsignal(signal.SIGINT)

    def replace(a, b):
        real(a, b)
        if not sent:
            sent.append(1)
            os.kill(os.getpid(), signal.SIGINT)

    monkeypatch.setattr(os, "replace", replace)
    try:
        with pytest.raises(KeyboardInterrupt):
            run._finish(True)
    finally:
        for c in run._copies:
            shutil.rmtree(c, ignore_errors=True)
    assert (root / "a.py").read_text() == "A = 1\n" and (root / "b.py").read_text() == "B = 1\n"
    assert run.report["changed"] == ["a.py", "b.py"] and signal.getsignal(signal.SIGINT) is before



def test_an_agent_ends_when_the_check_has_nothing_left_for_its_part(tmp_path, monkeypatch):
    """After a write, a check that ran its tests, with fewer failing than where the agent started and none of them in
    its part, ends the agent there (what finish would be allowed on): told only that nothing was in its files, a small
    model read and ran on for steps and its stage waited. A check that ran no tests ends nobody, nor one with as many
    failures as before, nor one that leaves a file of the part unwritten."""
    parts = [{"title": "a", "files": ["a.py"], "instructions": "", "needs": []},
             {"title": "b", "files": ["b.py"], "instructions": "", "needs": []},
             {"title": "c", "files": ["c.py", "d.py"], "instructions": "", "needs": []}]

    def agent(body, k):  # writes its first file, then would read on for as long as it is let
        me = _own(body)
        return _reply("write_file", path=me.split()[0], content="X = 1") if k == 1 else _reply("list_files", path=".")

    _script(monkeypatch, agent)

    def one(i, path, check, steps=4, before=3):
        root = tmp_path / f"{i}{path}{steps}{len(check)}{before}"
        root.mkdir()
        run = harness.Run("t", root, "http://x", "m", check, log=lambda m: None)
        a = harness.Agent("w", root, "http://x", "m", parts[i]["files"], path, max_steps=steps,
                          after_write=run._after_write(parts, i, before))
        return a.run()

    tests_ran = "python3 -c \"print('FAILED test_b.py::test_b - b.py: wrong'); print('1 failed, 2 passed'); raise SystemExit(1)\""
    a = one(0, "a.py", tests_ran)
    assert a.steps == 1 and a.verified and "nothing in a.py" in a.summary and "Your part is done" in a.messages[-1]["content"]
    b = one(1, "b.py", tests_ran)  # its own part is what fails: it goes on
    assert b.steps == 4 and not b.verified and "still fails in your part" in b.messages[3]["content"]
    c = one(2, "c.py", tests_ran)  # d.py is not written yet
    assert c.steps == 4 and not c.verified and "nothing it reports is in your files" in c.messages[3]["content"]
    same = one(0, "a.py as many fail", tests_ran, before=1)  # as many tests fail as before its write: it fixed nothing seen
    assert same.steps == 4 and not same.verified and "nothing it reports is in your files" in same.messages[3]["content"]
    unknown = one(0, "a.py nothing known", tests_ran, before=None)
    assert unknown.steps == 4 and not unknown.verified
    none = one(0, "a.py once more", "python3 -c \"print('no tests ran in 0.00s'); raise SystemExit(5)\"")
    assert none.steps == 4 and not none.verified and "ran no tests yet" in none.messages[3]["content"]


def test_what_every_agent_reads_first_is_read_once_before_they_start(tmp_path, monkeypatch):
    """The project and the task, then the parts, are exchanges of their own at the start of every agent's conversation,
    in the same words (the server keeps a prompt's state where its last message starts), and a request of one token
    reads them before any agent asks: agents that start together otherwise each read them. An agent's own message
    has its part only."""
    (tmp_path / "p").mkdir()
    root = tmp_path / "p"
    (root / "notes.txt").write_text("the ledger keeps integers\n")
    seen, lock = [], threading.Lock()

    def chat(base_url, body, timeout=900, stop=None):
        with lock:
            seen.append(body)
            k = sum(_own(b) == _own(body) and b.get("temperature") == body.get("temperature") for b in seen)
        if body.get("max_tokens") == 1:
            return {"choices": [{"message": {"role": "assistant", "content": "Yes"}}], "usage": {"completion_tokens": 1}}
        prompt = _own(body)
        mine = "a.py" if "Your files: a.py" in prompt else "b.py" if "Your files: b.py" in prompt else None
        if mine is None:  # the whole-task agent
            return [_reply("write_file", path="a.py", content="A = 1"), _reply("write_file", path="b.py", content="B = 2"),
                    _reply("finish", summary="both")][min(k, 3) - 1]
        return [_reply("write_file", path=mine, content="A = 1" if mine == "a.py" else "B = 2"), _reply("finish", summary="ok")][min(k, 2) - 1]

    monkeypatch.setattr(harness, "_chat", chat)
    run = harness.Run("Write a.py (A = 1) and b.py (B = 2).", root, "http://x", "m",
                      "python3 -c 'import a, b; assert a.A == 1 and b.B == 2'", log=lambda m: None)
    run.k, run.solos = 1, 1
    report = run.go()
    assert report["passed"] and "warm_s" in report
    first = seen[0]
    assert first["max_tokens"] == 1 and first["tools"] == harness.TOOLS  # (the tools are part of what the template writes first)
    head = first["messages"][:5]
    assert [m["role"] for m in first["messages"]] == ["system", "user", "assistant", "user", "assistant", "user"]
    assert head[0]["content"] == harness.SYSTEM and head[2]["content"] == harness.ACK == head[4]["content"]
    assert "the ledger keeps integers" in head[1]["content"] and "Write a.py (A = 1)" in head[1]["content"]
    assert "part 0" in head[3]["content"] and "part 1" in head[3]["content"] and "part 0" not in head[1]["content"]
    agents = [b for b in seen[1:] if b.get("max_tokens") != 1]
    assert agents and all(b["messages"][:5] == head for b in agents)
    assert all("the ledger keeps integers" not in _own(b) for b in agents)
    assert any("Your part: the whole task" in _own(b) and "Your files: a.py, b.py" in _own(b) for b in agents)
    assert any(_own(b).startswith("Your part: part 0") for b in agents)


def test_a_request_without_a_stop_event_is_sent(monkeypatch):
    """_chat with no stop event (the run's one-token request that reads its system message) goes through urllib: an
    import further down the function made ``urllib`` a local name there, and the call raised before it was sent."""
    import io
    import urllib.request

    sent = []

    class Reply(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def urlopen(req, timeout=None):
        sent.append((req.full_url, json.loads(req.data)))
        return Reply(b'{"choices": []}')

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    assert harness._chat("http://x", {"model": "m", "max_tokens": 1}) == {"choices": []}
    assert sent == [("http://x/v1/chat/completions", {"model": "m", "max_tokens": 1})]


def test_what_a_stages_agents_read_alike_is_a_message_read_once(tmp_path, monkeypatch):
    """The code the test writers are shown is the same for each of them: a message of its own after the run's shared
    exchange, read by a request of one token before they start. A short one stays the start of each agent's message."""
    (tmp_path / "p").mkdir()
    root = tmp_path / "p"
    seen, lock = [], threading.Lock()
    code = "A = 1\n" + "".join(f"# line {i}: the ledger keeps integers and nothing else\n" for i in range(40))

    def chat(base_url, body, timeout=900, stop=None):
        with lock:
            seen.append(body)
            k = sum(_own(b) == _own(body) and b.get("temperature") == body.get("temperature") for b in seen)
        if body.get("max_tokens") == 1:
            return {"choices": [{"message": {"role": "assistant", "content": "Yes"}}], "usage": {"completion_tokens": 1}}
        if "Your files: test_a.py" in _own(body):
            return [_reply("write_file", path="test_a.py", content="import a\n\n\ndef test_a():\n    assert a.A == 1"),
                    _reply("finish", summary="tests")][min(k, 2) - 1]
        return [_reply("write_file", path="a.py", content=code), _reply("finish", summary="code")][min(k, 2) - 1]

    monkeypatch.setattr(harness, "_chat", chat)
    import sys

    run = harness.Run("Write a.py (A = 1) and test_a.py with a test of it.", root, "http://x", "m",
                      f"{sys.executable} -m pytest -q -p no:cacheprovider", log=lambda m: None)
    run.k, run.solos = 1, 0
    report = run.go()
    assert report["passed"]
    warm = [b for b in seen if b.get("max_tokens") == 1]
    testers = [b for b in seen if b.get("max_tokens") != 1 and "Your files: test_a.py" in _own(b)]
    assert len(warm) == 2 and len({json.dumps(b["messages"][:7]) for b in testers}) == 1 and len(testers) >= 2
    stage = testers[0]["messages"][5]
    assert [m["role"] for m in testers[0]["messages"][:8]] == ["system", "user", "assistant", "user", "assistant", "user", "assistant", "user"]
    assert stage["content"].startswith("Written already, by the parts you build on:") and "line 39" in stage["content"]
    assert warm[1]["messages"][:7] == testers[0]["messages"][:7] and seen.index(warm[1]) < seen.index(testers[0])
    assert all("line 39" not in _own(b) for b in testers)
    coder = next(b for b in seen if b.get("max_tokens") != 1 and "Your files: a.py" in _own(b))
    assert coder["messages"][5]["content"].startswith("Your part: part 0")  # (the code's agents have no stage text)
    # a short text is not worth a message: it stays where it was
    parts = [{"title": "a", "files": ["a.py"], "instructions": "", "needs": []},
             {"title": "t", "files": ["test_a.py"], "instructions": "", "needs": [0]}]
    assert len(harness.built_on(parts, 1, root)) > harness._STAGE_APART
    assert harness.worker_prompt("t", parts, 1, "d", root=root, shared=False).startswith("Written already")
    assert harness.worker_prompt("t", parts, 1, "d", root=root, shared=False, split=True).startswith("Your part: part 1")
    assert harness.fixer_prompt("t", parts, 0, "d", "check", "out", root, shared=False, split=True).startswith("Your part: part 0")
    assert harness.fixer_prompt("t", parts, 0, "d", "check", "out", root, shared=False).startswith(harness.failing(parts, "check", "out", root))



def test_a_test_runs_output_comes_without_the_libraries_source(tmp_path):
    """pytest prints the library function a failure was raised in whole (subprocess.run: 4,300 characters a failure);
    the check's output as the agents are shown it keeps that frame's error and place, and the project's frames whole."""
    import sys

    from locals.solve import brief_output, run_check

    (tmp_path / "test_p.py").write_text(
        "import subprocess, sys\n\n\ndef test_runs():\n"
        "    subprocess.run([sys.executable, '-c', 'import sys; sys.exit(2)'], check=True)\n\n\n"
        "def test_counts():\n    total = 1 + 1\n    assert total == 3\n")
    check = f"{sys.executable} -m pytest -q -p no:cacheprovider"
    ok, whole, _ = run_check(check, tmp_path, keep=40000)
    ok2, short, _ = run_check(check, tmp_path, keep=40000, brief=True)
    assert not ok and not ok2 and "with Popen(" in whole and len(whole) > 4000
    assert "with Popen(" not in short and len(short) < 2000
    assert "CalledProcessError: Command" in short and "returned non-zero exit status 2" in short
    assert "subprocess.py:" in short  # (where it was raised)
    assert "def test_runs():" in short and "assert total == 3" in short and "2 failed" in short
    # a frame in the project keeps its source, whatever follows it; text that is no traceback is as it was
    mine = ("_____ test_x _____\n\n    def test_x():\n>       helper()\n\ntest_x.py:3: \n" + "_ " * 20 + "\n\n    def helper():\n"
            ">       raise ValueError('no')\nE       ValueError: no\n\nhelper.py:2: ValueError")
    assert brief_output(mine, tmp_path) == mine and brief_output("3 passed in 0.1s") == "3 passed in 0.1s"
    there = mine.replace("helper.py:2:", f"{tmp_path}/helper.py:2:")
    assert brief_output(there, tmp_path) == there  # (an absolute path inside the project is the project's)
    assert "def helper" not in brief_output(mine.replace("helper.py:2:", "/usr/lib/python3.12/helper.py:2:"), tmp_path)


def test_an_agent_that_repeats_itself_or_stops_writing_ends(tmp_path, monkeypatch):
    """A command run again with another number in it, saying the same again, is a loop the server's guard does not see; and an agent that
    has written and then reads and runs eight times is not going to fix anything. Both end: their row is the others'."""
    def loop(body, k):
        return _reply("write_file", path="a.py", content="A = 1") if k == 1 else _reply("run", command=f"echo test{k}")

    _script(monkeypatch, loop)
    a = harness.Agent("w0", tmp_path, "http://x", "m", ["a.py"], "loop", max_steps=20).run()
    assert a.steps == 6 and a.trace[-1] == "the same call five times: ended"

    calls = [("list_files", {"path": "."}), ("read_file", {"path": "a.py"})] + [("run", {"command": f"echo {c}"}) for c in "abcdefghijkl"]

    def stall(body, k):
        return _reply("write_file", path="a.py", content="A = 2") if k == 1 else _reply(calls[k - 2][0], **calls[k - 2][1])

    _script(monkeypatch, stall)
    a = harness.Agent("w0", tmp_path, "http://x", "m", ["a.py"], "stall", max_steps=20).run()
    assert a.steps == 9 and a.trace[-1] == "eight steps without a change: ended"

    def reads(body, k):  # nothing written yet: looking around a project is not a stall
        return _reply(calls[k - 1][0], **calls[k - 1][1])

    _script(monkeypatch, reads)
    a = harness.Agent("w0", tmp_path, "http://x", "m", ["b.py"], "reads", max_steps=12).run()
    assert a.steps == 12 and not any("ended" in t for t in a.trace)


def test_a_whole_task_agent_that_ended_is_started_again_for_a_repair_round(tmp_path, monkeypatch):
    """The parts fail the check and the run's whole-task agents have ended: the repair round starts new ones in the
    project as the parts left it, shown the failing check as the round's fixers are, with every file their own."""
    (tmp_path / "p").mkdir()
    root = tmp_path / "p"

    def agent(body, k):
        prompt = _own(body)
        if prompt.startswith("Your part: the whole project"):  # the repair round's whole-task agent: both sides
            return [_reply("write_file", path="a.py", content="A = 1"), _reply("write_file", path="b.py", content="B = 2"),
                    _reply("finish", summary="both")][min(k, 3) - 1]
        if prompt.startswith("Your part: the whole task"):  # the run's own: gives up (finish is refused twice)
            return _reply("finish", summary="cannot")
        mine = "a.py" if "Your files: a.py" in prompt else "b.py"  # the parts' agents and fixers: never right
        return [_reply("write_file", path=mine, content="X = 0"), _reply("finish", summary="ok")][min(k, 2) - 1]

    _script(monkeypatch, agent)
    run = harness.Run("Write a.py (A = 1) and b.py (B = 2).", root, "http://x", "m",
                      "python3 -c 'import a, b; assert a.A == 1 and b.B == 2, \"a.py b.py: wrong values\"'", log=lambda m: None)
    report = run.go()
    assert report["passed"] and report["won_by"].startswith("j1.")
    assert (root / "a.py").read_text() == "A = 1\n" and (root / "b.py").read_text() == "B = 2\n"
    joint = next(a for a in run.agents if a.name == report["won_by"])
    assert joint.messages[5]["content"].startswith("All parts are written, and the project's check fails")
    assert "X = 0" in joint.messages[5]["content"]  # (the files as the parts left them)
    assert sum(a.name.startswith("j") for a in run.agents) == 2 and all(a.state == "done" for a in run.solo)


def test_a_change_an_agent_tried_on_anothers_file_is_tried_as_a_version_of_it(tmp_path, monkeypatch):
    """An agent may not write another part's file; what it tried to write there is a version of that part the check
    picks among (a test writer that found the bug in cli.py could only be refused, three times)."""
    (tmp_path / "p").mkdir()
    root = tmp_path / "p"

    def agent(body, k):
        if "Your files: a.py" in _own(body):  # writes its own file, and the other part's as it should be
            return [_reply("write_file", path="a.py", content="A = 1"), _reply("write_file", path="b.py", content="B = 2"),
                    _reply("finish", summary="a")][min(k, 3) - 1]
        return [_reply("write_file", path="b.py", content="B = 0"), _reply("finish", summary="b")][min(k, 2) - 1]

    _script(monkeypatch, agent)
    run = harness.Run("Write a.py (A = 1) and b.py (B = 2).", root, "http://x", "m",
                      "python3 -c 'import a, b; assert a.A == 1 and b.B == 2, \"b.py: B is wrong\"'", log=lambda m: None, rounds=0)
    run.k, run.solos = 1, 0
    report = run.go()
    assert report["passed"] and (root / "b.py").read_text() == "B = 2\n" and not report["repairs"]
    a = next(x for x in run.agents if x.owns == ["a.py"])
    assert a.proposed == [("b.py", None, "B = 2")] and a.wrote == ["a.py"]
    assert any("passed on as a suggestion" in m.get("content", "") for m in a.messages if m["role"] == "tool")
    # edits are made on the file as the project has it, one after another; one that does not apply is left out
    from types import SimpleNamespace

    (root / "a.py").write_text("A = 0\nB = 1\n")
    run = harness.Run("t", root, "http://x", "m", "true", log=lambda m: None)
    parts = [{"title": "a", "files": ["a.py"], "instructions": "", "needs": []},
             {"title": "t", "files": ["test_a.py"], "instructions": "", "needs": [0]}]
    tester = SimpleNamespace(owns=["test_a.py"], proposed=[("a.py", "A = 0", "A = 1"), ("a.py", "B = 1", "B = 2"),
                                                             ("a.py", "not there", "x"), ("other.py", None, "x")])
    assert run._proposals(parts, [tester]) == {0: [{"a.py": "A = 1\nB = 2\n"}]} and run._proposers == {0: ["test_a.py"]}
    assert "tried to change your files" in harness.fixer_prompt("t", parts, 0, "d", "check", "out", root, tried=["test_a.py"])


def test_a_whole_task_agent_behind_the_project_gives_way_at_a_repair_round(tmp_path, monkeypatch):
    """The run's whole-task agents are still at work when the parts fail the check, their copies no further than
    the project: they are stopped, and the round's new ones start from the project. One that is ahead goes on."""
    (tmp_path / "p").mkdir()
    root = tmp_path / "p"

    def agent(body, k):
        prompt = _own(body)
        if prompt.startswith("Your part: the whole project"):
            return [_reply("write_file", path="a.py", content="A = 1"), _reply("write_file", path="b.py", content="B = 2"),
                    _reply("finish", summary="both")][min(k, 3) - 1]
        if prompt.startswith("Your part: the whole task"):  # reads on and on, writing nothing
            time.sleep(0.05)
            return _reply("read_file", path=f"notes{k}.txt")
        mine = "a.py" if "Your files: a.py" in prompt else "b.py"
        return [_reply("write_file", path=mine, content="X = 0"), _reply("finish", summary="ok")][min(k, 2) - 1]

    _script(monkeypatch, agent)
    run = harness.Run("Write a.py (A = 1) and b.py (B = 2).", root, "http://x", "m",
                      "python3 -c 'import a, b; assert a.A == 1 and b.B == 2, \"a.py b.py: wrong values\"'", log=lambda m: None,
                      max_steps=100)
    report = run.go()
    assert report["passed"] and report["won_by"].startswith("j1.")
    first = [a for a in run.agents if a.name.startswith("s")]
    assert len(first) == 2 and all(a.steps < 200 and any("stopped for repair round 1" in t for t in a.trace) for a in first)
    # ahead: fewer tests fail in its copy than in the project
    from types import SimpleNamespace

    run = harness.Run("t", root, "http://x", "m", "true", log=lambda m: None)
    ahead, behind, unknown = (SimpleNamespace(state="working", stop=threading.Event(), failing=f, unread=False, trace=[])
                              for f in (1, 3, None))
    run.solo, run._failing, run.solos = [ahead, behind, unknown], 3, 0
    assert run._renew_solo([], 1, "") == []
    assert not ahead.stop.is_set() and behind.stop.is_set() and unknown.stop.is_set()


def _says(text: str, code: int = 1) -> str:
    """A check that prints ``text`` and exits with ``code``."""
    return f"python3 -c \"import sys; sys.stdout.write(bytes.fromhex('{text.encode().hex()}').decode()); raise SystemExit({code})\""


# go test, one test failing (without -v it lists only the tests that fail), and a package that does not compile
GO_FAILS = ("--- FAIL: TestTotal (0.00s)\n    ledger_test.go:12: Total() = 3, want 4\nFAIL\n"
            "FAIL\texample.com/ledger\t0.012s\nok  \texample.com/ledger/rows\t0.011s\nFAIL\n")
GO_NO_BUILD = ("# example.com/ledger [example.com/ledger.test]\n./ledger_test.go:9:7: undefined: Total\n"
               "FAIL\texample.com/ledger [build failed]\nFAIL\n")
# node --test (node 26, through "npm test --silent"), one test of two failing
NODE_FAILS = ("\u2716 total of none (1.036917ms)\n\u2714 a row (0.086125ms)\n\u2139 tests 2\n\u2139 suites 0\n\u2139 pass 1\n"
              "\u2139 fail 1\n\u2139 cancelled 0\n\u2139 skipped 0\n\u2139 todo 0\n\u2139 duration_ms 78.974291\n\n"
              "\u2716 failing tests:\n\ntest at ledger.test.js:4:1\n\u2716 total of none (1.036917ms)\n"
              "  AssertionError [ERR_ASSERTION]: Expected values to be strictly equal:\n\n  1 !== 0\n")


def test_a_check_whose_summary_is_not_read_ends_nobody(tmp_path, monkeypatch):
    """go test says "ok  pkg  0.01s" or "FAIL" and node "pass 1, fail 1" on lines of their own: no summary read here,
    so nothing is known of the tests that ran or failed. That is not "no tests ran": an agent is told what it was
    told before (nothing reported is in its files), not to finish, and a whole-task agent still at work when a
    repair round starts goes on. Only a summary that says so (pytest's, unittest's) is read as no tests."""
    for out in (GO_FAILS, GO_NO_BUILD, NODE_FAILS, "make: *** [test] Error 1\n", ""):
        assert harness._ran_tests(out) is None and harness._count(out) is None
    for out in ("1 failed, 2 passed in 0.03s", "Ran 3 tests in 0.001s\n\nFAILED (failures=1)", "test result: FAILED. 2 passed; 1 failed;",
                "Tests:       1 failed, 2 passed, 3 total"):
        assert harness._ran_tests(out) is True and harness._count(out) == 1
    for out in ("no tests ran in 0.00s", "ERROR test_a.py\n1 error in 0.05s", "2 errors in 0.11s",
                "Ran 0 tests in 0.000s\n\nNO TESTS RAN"):
        assert harness._ran_tests(out) is False and harness._count(out) is None

    parts = [{"title": "the code", "files": ["ledger.go"], "instructions": "", "needs": []},
             {"title": "the rows", "files": ["rows/rows.go"], "instructions": "", "needs": []}]

    def agent(body, k):  # writes its file, then would read on for as long as it is let
        return _reply("write_file", path="rows/rows.go", content="package rows") if k == 1 else _reply("list_files", path=".")

    _script(monkeypatch, agent)
    for n, out in enumerate((GO_FAILS, GO_NO_BUILD, NODE_FAILS)):
        root = tmp_path / f"p{n}"
        root.mkdir()
        run = harness.Run("t", root, "http://x", "m", _says(out), log=lambda m: None)
        a = harness.Agent("w", root, "http://x", "m", parts[1]["files"], f"rows {n}", max_steps=4,
                          after_write=run._after_write(parts, 1, 3)).run()
        said = a.messages[3]["content"]
        assert a.steps == 4 and not a.verified and not a.finish_now
        assert "nothing it reports is in your files." in said and "no tests" not in said and "finish" not in said

    # a whole-task agent: its copy is not known to be behind, and the repair round leaves it at work
    from types import SimpleNamespace

    root = tmp_path / "solo"
    root.mkdir()
    for out, unread, stopped in ((GO_FAILS, True, False), (NODE_FAILS, True, False), ("no tests ran in 0.00s", False, True),
                                 ("3 failed, 1 passed in 0.1s", False, True), ("1 failed, 3 passed in 0.1s", False, False)):
        run = harness.Run("t", root, "http://x", "m", _says(out), log=lambda m: None)
        a = SimpleNamespace(root=root, state="working", stop=threading.Event(), failing=None, unread=False, trace=[],
                            after_write=None, won_files=None, verified=False)
        assert run._solo_word(a).startswith("The project's check after this change still fails:")
        assert a.unread is unread
        run.solo, run._failing, run.solos = [a], 3, 0
        assert run._renew_solo([], 1, "") == [] and a.stop.is_set() is stopped, out


def test_reading_a_file_a_page_at_a_time_is_not_a_loop(tmp_path, monkeypatch):
    """sed -n '1,80p' f, then '81,160p', and so on: the same command but for its numbers, each time with other
    lines. That is reading, and the agent goes on (the same command saying the same again is a loop: the test
    above). Pages past the end of the file say nothing, again and again, and that is one."""
    words = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india", "juliet", "kilo"]
    (tmp_path / "long.txt").write_text("".join(f"{words[i % 11]} {words[i * i % 7]} {words[i // 9 % 11]}\n" for i in range(600)))

    def pages(body, k):
        if k > 7:
            return _reply("finish", summary="read")
        return _reply("run", command=f"sed -n '{80 * (k - 1) + 1},{80 * k}p' long.txt")

    _script(monkeypatch, pages)
    a = harness.Agent("w0", tmp_path, "http://x", "m", ["b.py"], "pages", max_steps=20).run()
    said = [m["content"] for m in a.messages if m["role"] == "tool"]
    assert a.steps == 8 and a.state == "done" and a.summary == "read" and not any("ended" in t for t in a.trace)
    assert len(said) == 8 and all("alpha" in s for s in said[:7]) and len(set(said[:7])) == 7
    assert not any("the same call" in s or "the same two calls" in s for s in said)

    def past_the_end(body, k):
        return _reply("run", command=f"sed -n '{700 + 80 * k},{779 + 80 * k}p' long.txt")

    _script(monkeypatch, past_the_end)
    a = harness.Agent("w1", tmp_path, "http://x", "m", ["b.py"], "past the end", max_steps=20).run()
    assert a.steps == 5 and a.trace[-1] == "the same call five times: ended"


def test_a_winner_that_named_its_own_files_takes_the_parts_files_out(tmp_path):
    """A whole-task agent that started while the model planned names its files itself. When its copy passes, the run
    takes its files and takes out what the parts put in the staging copy that its copy does not have: its lib.py
    beside the parts' store.py and their tests failed a check its own copy had passed, and the run ended failed
    with a passing project in hand. Where the check fails there all the same, the staging copy is as it was."""
    import sys
    from types import SimpleNamespace

    from locals.solve import run_check

    check = f"{sys.executable} -m pytest -q -p no:cacheprovider"
    stage, copy = tmp_path / "stage", tmp_path / "s0"
    stage.mkdir()
    copy.mkdir()
    for d in (stage, copy):  # the project's own file, in both
        (d / "keep.py").write_text("K = 1\n")
    # the parts' work, staged: lib.py with one name for the list, store.py and tests that use it
    parts = {"lib.py": "class Todo:\n    def __init__(self):\n        self.tasks = []\n",
             "store.py": "def dump(t):\n    return list(t.tasks)\n",
             "test_store.py": "from lib import Todo\nfrom store import dump\n\n\ndef test_dump():\n    assert dump(Todo()) == [1]\n"}
    # the winner's: lib.py with another, its own store and test under its own names
    mine = {"lib.py": "class Todo:\n    def __init__(self):\n        self.items = []\n",
            "lib_store.py": "def dump(t):\n    return list(t.items)\n",
            "test_lib.py": "from lib import Todo\nfrom lib_store import dump\n\n\ndef test_dump():\n    assert dump(Todo()) == []\n"}
    for f, c in mine.items():
        (copy / f).write_text(c)
    run = harness.Run("t", stage, "http://x", "m", check, log=lambda m: None)
    run._stage(parts)
    assert not run_check(check, stage)[0] and run_check(check, copy)[0]
    run.solo = [SimpleNamespace(name="s0", root=copy, won_files=dict(mine))]
    assert run._take_solo() is not None and run.report["won_by"] == "s0"
    assert sorted(f.name for f in stage.glob("*.py")) == ["keep.py", "lib.py", "lib_store.py", "test_lib.py"]
    assert (stage / "lib.py").read_text() == mine["lib.py"] and run_check(check, stage)[0]

    # a winner whose files do not pass in the staging copy: every file there is as the parts left it
    for f in mine:
        (stage / f).unlink()
    run = harness.Run("t", stage, "http://x", "m", check, log=lambda m: None)
    run._stage(parts)
    broken = dict(mine, **{"test_lib.py": mine["test_lib.py"].replace("== []", "== [2]")})
    run.solo = [SimpleNamespace(name="s1", root=copy, won_files=broken)]
    assert run._take_solo() is None and "won_by" not in run.report
    assert {f.name: f.read_text() for f in stage.glob("*.py")} == dict(parts, **{"keep.py": "K = 1\n"})


def test_whole_task_agents_start_while_the_model_plans(tmp_path, monkeypatch):
    """A task that names no files is planned by the model, a call of 10 to 20 s: the whole-task agents start before
    it returns, on the project and the task alone, with no list of files; the parts' agents come after the plan,
    and their conversations start with the same exchange."""
    from locals import plan as planning

    (tmp_path / "p").mkdir()
    root = tmp_path / "p"
    (root / "test_m.py").write_text("import m\n\n\ndef test_m():\n    assert m.M == 1\n")
    started, lock = {}, threading.Lock()
    release = threading.Event()

    def make_plan(base_url, model, task, digest, project=None, log=None):
        release.wait(5)  # (the planning call: it returns once a whole-task agent has asked)
        with lock:
            started["plan returned"] = time.time()
        return [{"title": "m", "files": ["m.py"], "instructions": "write it", "needs": []},
                {"title": "n", "files": ["n.py"], "instructions": "write it", "needs": []}]

    def agent(body, k):
        prompt = _own(body)
        with lock:
            started.setdefault("whole" if prompt.startswith("Your part: the whole task") else "part",
                               (time.time(), list(body["messages"])))  # (a copy: the agent's list grows)
        if prompt.startswith("Your part: the whole task"):
            release.set()
            time.sleep(0.3)
            return [_reply("list_files", path="."), _reply("list_files", path="x")][k % 2]
        mine = "m.py" if "Your files: m.py" in prompt else "n.py"
        return [_reply("write_file", path=mine, content="M = 1"), _reply("finish", summary="ok")][min(k, 2) - 1]

    _script(monkeypatch, agent)
    monkeypatch.setattr(harness, "make_plan", make_plan)
    assert planning.named_parts("Make the module the test needs.", root) is None  # (so the model is asked)
    assert planning.named_parts("Write m.py.", root) is not None
    import sys

    run = harness.Run("Make the module the test needs.", root, "http://x", "m", f"{sys.executable} -m pytest -q -p no:cacheprovider",
                      log=lambda m: None)
    run.k = 1
    report = run.go()
    assert report["passed"] and (root / "m.py").read_text() == "M = 1\n"
    assert started["whole"][0] < started["plan returned"] < started["part"][0]
    whole, part = started["whole"][1], started["part"][1]
    assert [m["role"] for m in whole] == ["system", "user", "assistant", "user"] and "decide which files" in whole[3]["content"]
    assert "The team's parts" not in json.dumps(whole) and whole[:3] == part[:3] and part[3]["content"].startswith("The team's parts:")
    first = next(a for a in run.agents if a.name == "s0")
    assert first.owns == [] and isinstance(first.owns, harness._AnyFile) and "test_m.py" in first.readonly
    assert "warm_s" not in report  # (the whole-task agents read the shared start: no request to warm it)


def test_a_name_no_file_can_have_is_no_file(tmp_path):
    """A model once wrote 3,000 characters as a file's name: looking for it raised "File name too long" and ended the
    run. To an agent's tools it is no such file, and the plan leaves it out."""
    from locals import plan

    a = harness.Agent("w0", tmp_path, "http://x", "m", harness._AnyFile(), "x")
    long = "lops maur " * 300 + ".py"
    for tool, args in (("read_file", {"path": long}), ("list_files", {"path": long}), ("write_file", {"path": long, "content": "x"}),
                       ("edit_file", {"path": long, "old": "a", "new": "b"}), ("read_file", {"path": "a\nb.py"}),
                       ("write_file", {"path": "d/" + "é" * 200 + ".py", "content": "x"})):
        assert isinstance(a._tool(tool, args), str)
    assert not list(tmp_path.iterdir())
    assert a._tool("write_file", {"path": "d/" + "é" * 120 + ".py", "content": "x"}).startswith("wrote")
    parts = plan.normalize({"parts": [{"title": "a", "files": [long, "a.py"], "instructions": "", "needs": []},
                                       {"title": "b", "files": [long], "instructions": "", "needs": []}]})
    assert [p["files"] for p in parts] == [["a.py"]]
    assert plan.writable(parts, "write " + long, tmp_path) and plan.cover(parts, "write " + long, tmp_path)
