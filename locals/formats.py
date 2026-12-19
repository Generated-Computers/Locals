"""Tool-call formats of chat models, for the server's reply grammar and parser.

Every model family writes a tool call its own way, as its chat template
shows it (and the template renders earlier calls the same way):

  qwen_xml     Qwen3.5, Qwen3-Coder   <tool_call>\\n<function=NAME>\\n<parameter=P>\\nV\\n</parameter>\\n</function>\\n</tool_call>
  zaya_xml     ZAYA1, ZAYA1.5         qwen_xml's call inside <zyphra_tool_call>...</zyphra_tool_call>
  hermes       Qwen2.5, Qwen3, Hermes <tool_call>\\n{"name": "NAME", "arguments": {...}}\\n</tool_call>
  llama3_json  Llama 3.1-3.3          {"name": "NAME", "parameters": {...}}   (the whole reply; one call)
  mistral      Mistral 7B v0.3        [TOOL_CALLS] [{"name": "NAME", "arguments": {...}}, ...]
  mistral_v11  Ministral 3, Devstral  [TOOL_CALLS]NAME[ARGS]{...}
  minicpm_xml  MiniCPM5               <function name="NAME"><param name="P">V</param></function>   (V with <, & or a
               newline as <![CDATA[...]]>)
  lfm2_python  LFM2.5                 <|tool_call_start|>[NAME(P='text', N=3, O={"k": 1}), ...]<|tool_call_end|>
  flint_xml    Flint                  <tool_call>NAME<arg_key>P</arg_key><arg_value>V</arg_value></tool_call>
  fallback     templates without tools (Gemma 3, ...): the tools are described in
               the system prompt and calls use the hermes form

``detect(tokenizer)`` picks the format from the chat template. A format gives
the reply grammar (free text that cannot start a call, then calls whose
fixed parts are literal, so the engine writes them as forced spans and a reply
always parses), the parser back to OpenAI ``tool_calls``, where a call starts
(for streaming), and the message adjustments its template needs.
"""

from __future__ import annotations

import json
import re
import uuid
from functools import lru_cache
from typing import Any, List, Optional, Tuple

THINK_CLOSE = "</think>"


def _alts(names: List[str]) -> str:
    return "(" + "|".join(re.escape(n) for n in names) + ")" if names else r"[A-Za-z0-9_.\-]+"


_JSTR = r'"([^"\\\x00-\x1f]|\\["\\/bfnrt]|\\u[0-9a-fA-F]{4})*"'
_JNUM = r"-?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][-+]?[0-9]+)?"


def _json_value(depth: int, sp: str) -> str:
    scalar = f"({_JSTR}|{_JNUM}|true|false|null)"
    if depth <= 0:
        return scalar
    inner = _json_value(depth - 1, sp)
    obj = r"\{" + sp + "(" + _JSTR + sp + ":" + sp + inner + "(" + sp + "," + sp + _JSTR + sp + ":" + sp + inner + ")*)?" + sp + r"\}"
    arr = r"\[" + sp + "(" + inner + "(" + sp + "," + sp + inner + ")*)?" + sp + r"\]"
    return "(" + scalar + "|" + obj + "|" + arr + ")"


@lru_cache(maxsize=4)
def json_args_regex(space: str = r"[ ]?") -> str:
    """Any JSON object four levels deep (an object of lists of objects of lists: Hermes Agent's
    clarify tool), with JSON's string escapes (\\uXXXX too) and numbers, and ``space`` allowed between
    JSON tokens (the templates write ``", "`` and ``": "``). About 700 automaton states."""
    inner = _json_value(3, space)
    return (r"\{" + space + "(" + _JSTR + space + ":" + space + inner + "(" + space + "," + space + _JSTR + space + ":"
            + space + inner + ")*)?" + space + r"\}")


def _json_object_at(text: str, i: int) -> Tuple[Optional[Any], int]:
    """The JSON value starting at ``text[i]`` and the index after it (None, i if none)."""
    try:
        v, end = json.JSONDecoder().raw_decode(text, i)
        return v, end
    except ValueError:
        return None, i


def _args_of(obj: dict, key: str) -> dict:
    a = obj.get(key)
    if a is None:
        a = obj.get("arguments", obj.get("parameters", {}))
    if isinstance(a, str):
        try:
            a = json.loads(a)
        except ValueError:
            a = {"value": a}
    return a if isinstance(a, dict) else {"value": a}


class ToolFormat:
    """Base: the hermes form (JSON inside <tool_call> tags)."""

    name = "hermes"
    opener = "<tool_call>"  # text that starts the calls of a reply; free text never contains it
    closer = "</tool_call>"  # text that ends one call ("" if calls end with the reply)
    multi = True  # several calls in one reply
    args_key = "arguments"
    native_tools = True  # the template renders the tools itself
    replay_raw = True  # a turn with calls may be replayed as the reply text it was parsed from
    think_open, think_close = "<think>", "</think>"  # how the model marks its reasoning
    think_sep = "\\n\\n"  # between the end of the reasoning and the reply (a regex)
    opens_thinking = False  # the model opens its reasoning block itself, thinking on or not (Gemma 4)

    # -- grammar -----------------------------------------------------------------------
    def free_text(self) -> str:
        from .oai import not_containing

        return not_containing(self.opener)

    def call(self, names: List[str]) -> str:
        return ("<tool_call>\\n\\{\"name\": \"" + _alts(names) + "\", \"" + self.args_key + "\": " + json_args_regex()
                + "\\}\\n</tool_call>")

    def calls(self, call: str, many: bool, at_least_one: bool) -> str:
        if not (self.multi and many):
            return call
        return call + "(\\n" + call + ")*"

    def reply_regex(self, names: List[str], tool_choice: Any = "auto", thinking: bool = False, preamble: bool = True,
                    parallel: bool = True, call=None) -> Optional[str]:
        """The grammar of a reply to a request offering tools ``names``
        (``preamble=False``: a reply that must call starts with the call;
        ``parallel=False``: at most one call; ``call``: the grammar of one call
        of the chosen names, where a format types its calls)."""
        if not names:
            return None
        free = self.free_text()
        if tool_choice == "none":
            body = free
        else:
            chosen = names
            if isinstance(tool_choice, dict):
                fn = (tool_choice.get("function") or {}).get("name") or tool_choice.get("name")
                chosen = [fn] if fn in names else names
            one = call(chosen) if call is not None else self.call(chosen)
            calls = self.calls(one, many=parallel and not isinstance(tool_choice, dict), at_least_one=True)
            if tool_choice == "required" or isinstance(tool_choice, dict):
                body = (free if preamble else "") + calls
            else:
                body = free + "(" + calls + ")?"
        if thinking:
            from .oai import not_containing

            body = not_containing(THINK_CLOSE) + "</think>" + self.think_sep + body
        return body

    # -- parsing -----------------------------------------------------------------------
    def split(self, text: str) -> Tuple[str, str]:
        """(free text, the calls part) of a reply after its thinking."""
        i = text.find(self.opener)
        return (text, "") if i < 0 else (text[:i], text[i:])

    def parse_calls(self, part: str) -> List[Tuple[str, dict]]:
        out = []
        pos = 0
        while True:
            i = part.find(self.opener, pos)
            if i < 0:
                break
            j = i + len(self.opener)
            while j < len(part) and part[j] in " \n":
                j += 1
            obj, end = _json_object_at(part, j)
            if isinstance(obj, dict) and obj.get("name"):
                out.append((str(obj["name"]), _args_of(obj, self.args_key)))
            pos = max(end, j)
        return out

    def count_complete(self, text: str) -> int:
        part = self.split(text)[1]  # a closing tag in the free text before the calls is not a call
        return part.count(self.closer) if self.closer else len(self.parse_calls(part))

    def cut_after(self, text: str, n: int) -> str:
        """``text`` up to the end of its ``n``-th complete call (all of it if fewer)."""
        if not self.closer:
            return text
        free, part = self.split(text)
        i = -1
        for _ in range(n):
            i = part.find(self.closer, i + 1)
            if i < 0:
                return text
        return free + part[: i + len(self.closer)]

    # -- messages ----------------------------------------------------------------------
    def new_id(self) -> str:
        return "call_" + uuid.uuid4().hex[:24]

    def prepare(self, msgs: List[dict], tools: List[dict]) -> Tuple[List[dict], Optional[List[dict]]]:
        """Messages and tools as this model's template takes them."""
        return msgs, (tools or None)


class QwenXML(ToolFormat):
    name = "qwen_xml"
    opener = "<tool_call>"
    closer = "</tool_call>"

    def free_text(self) -> str:
        from .oai import FREE_TEXT, not_containing

        return not_containing(*FREE_TEXT)

    def call(self, names: List[str]) -> str:
        from .oai import call_regex

        return call_regex(names)

    def parse_calls(self, part: str) -> List[Tuple[str, dict]]:
        from .oai import qwen_calls

        return [(name, args) for name, args, _ in qwen_calls(part)]

    def count_complete(self, text: str) -> int:
        from .oai import qwen_calls

        return len(qwen_calls(self.split(text)[1]))

    def cut_after(self, text: str, n: int) -> str:
        """``text`` up to the end of its ``n``-th complete call, by the parser (a "</tool_call>" inside a
        value is not the end of a call)."""
        from .oai import qwen_calls

        free, part = self.split(text)
        calls = qwen_calls(part)
        return text if len(calls) <= n else free + part[: calls[n - 1][2]]


class ZayaXML(QwenXML):
    """ZAYA1 and ZAYA1.5 (Zyphra): Qwen3.5's calls in outer tags of their own,
    ``<zyphra_tool_call>\\n<function=NAME>\\n<parameter=P>\\nV\\n</parameter>\\n</function>\\n</zyphra_tool_call>``."""

    name = "zaya_xml"
    opener = "<zyphra_tool_call>"
    closer = "</zyphra_tool_call>"

    def free_text(self) -> str:
        from .oai import not_containing

        return not_containing(self.opener, "<function=")

    def call(self, names: List[str]) -> str:
        from .oai import call_regex

        return call_regex(names, wrap=(self.opener, self.closer))

    def calls(self, call: str, many: bool, at_least_one: bool) -> str:
        # The template ends every call with a newline, the last one too, so the model writes one before it ends
        # its turn: without it in the grammar that newline could only start another call (asked for two cities'
        # weather, it called four times).
        return call + ("(\\n" + call + ")*" if self.multi and many else "") + "\\n?"

    def _calls(self, part: str):
        from .oai import qwen_calls

        return qwen_calls(part, wrap=(self.opener, self.closer))

    def parse_calls(self, part: str) -> List[Tuple[str, dict]]:
        return [(name, args) for name, args, _ in self._calls(part)]

    def count_complete(self, text: str) -> int:
        return len(self._calls(self.split(text)[1]))

    def cut_after(self, text: str, n: int) -> str:
        free, part = self.split(text)
        calls = self._calls(part)
        return text if len(calls) <= n else free + part[: calls[n - 1][2]]


class Hermes(ToolFormat):
    pass


def _py_value(node):
    """A literal of a Python-style call's argument (strings, numbers, True/False/None, and the JSON the
    template writes for lists and objects: true/false/null too)."""
    import ast

    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name) and node.id in ("true", "false", "null", "True", "False", "None"):
        return {"true": True, "false": False, "null": None, "True": True, "False": False, "None": None}[node.id]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)) and isinstance(node.operand, ast.Constant):
        v = node.operand.value
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return -v if isinstance(node.op, ast.USub) else v
    if isinstance(node, (ast.List, ast.Tuple)):
        return [_py_value(e) for e in node.elts]
    if isinstance(node, ast.Dict):
        return {_py_value(k): _py_value(v) for k, v in zip(node.keys, node.values)}
    raise ValueError(f"not a literal: {ast.dump(node)[:80]}")


def _py_calls(inner: str) -> List[Tuple[int, int]]:
    """Spans of the complete calls in a Python-style call list's text after its "[" (the list may be
    unfinished: a reply still streaming), found by brackets outside of quoted strings."""
    spans, depth, start, i, quote = [], 0, None, 0, ""
    while i < len(inner):
        c = inner[i]
        if quote:
            if c == "\\":
                i += 1
            elif c == quote:
                quote = ""
        elif c in "'\"":
            quote = c
        elif c in "([{":
            if depth == 0 and start is None:
                start = inner.rfind(",", 0, i) + 1  # the call's name starts after the last separator
            depth += 1
        elif c in ")]}":
            if depth == 0:  # the list's own "]"
                break
            depth -= 1
            if depth == 0 and c == ")" and start is not None:
                spans.append((len(inner[:start]) + len(inner[start:i]) - len(inner[start:i].lstrip()), i + 1))
                start = None
        i += 1
    return spans


def _py_args(body: str) -> List[str]:
    """A Python-style call's arguments, split at the commas outside quotes and brackets."""
    parts, cur, depth, quote, i = [], "", 0, "", 0
    while i < len(body):
        c = body[i]
        if quote:
            if c == "\\":
                cur += body[i:i + 2]
                i += 2
                continue
            if c == quote:
                quote = ""
        elif c in "'\"":
            quote = c
        elif c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
        elif c == "," and depth == 0:
            parts.append(cur)
            cur, i = "", i + 1
            continue
        cur += c
        i += 1
    return parts + [cur] if cur.strip() else parts


class LFM2Python(ToolFormat):
    """LFM2.5 (Liquid): the calls of a reply as one Python-style list,
    ``<|tool_call_start|>[get_weather(city='Paris'), run(cmd='ls')]<|tool_call_end|>``; a string argument in
    single quotes with backslash escapes, a number or True/False/None as Python writes it, a list or an
    object as JSON. The prompt always opens a think block (its template has no switch): the model always
    thinks, and its reasoning ends with "</think>" right before the reply."""

    name = "lfm2_python"
    opener = "<|tool_call_start|>"
    closer = "<|tool_call_end|>"
    think_sep = ""

    def call(self, names: List[str]) -> str:
        from .oai import PARAM_RE_

        text = "'([^'\\\\\\n\\r]|\\\\[^\\n])*'"
        num = "-?(0|[1-9][0-9]*)(\\.[0-9]+)?([eE][-+]?[0-9]+)?"
        arr = "\\[[ ]?(" + _json_value(3, "[ ]?") + "(,[ ]?" + _json_value(3, "[ ]?") + ")*)?[ ]?\\]"
        value = "(" + text + "|" + num + "|True|False|None|" + json_args_regex() + "|" + arr + ")"
        arg = PARAM_RE_ + "=" + value
        return _alts(names) + "\\((" + arg + "(, " + arg + ")*)?\\)"

    def calls(self, call: str, many: bool, at_least_one: bool) -> str:
        inner = call + ("(, " + call + ")*" if self.multi and many else "")
        return "<\\|tool_call_start\\|>\\[" + inner + "\\]<\\|tool_call_end\\|>"

    def _inner(self, part: str) -> str:
        i = part.find(self.opener)
        s = part[i + len(self.opener):] if i >= 0 else ""
        return s[1:] if s.startswith("[") else ""

    def parse_calls(self, part: str) -> List[Tuple[str, dict]]:
        """The calls, by name and keyword arguments. Names are read as the grammar lets the model write them,
        not as Python's: Context7's resolve-library-id(...) and Grep(-n=True) were valid under the grammar,
        and Python's parser dropped them (the call came back as the reply's text)."""
        import ast

        inner, out = self._inner(part), []
        for a, b in _py_calls(inner):
            text = inner[a:b].strip()
            i = text.find("(")
            name = text[:i].strip()
            if i <= 0 or not text.endswith(")") or not name:
                continue
            args = {}
            try:
                for piece in _py_args(text[i + 1:-1]):
                    key, eq, value = piece.partition("=")
                    key = key.strip()
                    if not eq or not key or any(c in key for c in "'\"()[]{} "):
                        raise ValueError(piece)
                    args[key] = _py_value(ast.parse(value.strip(), mode="eval").body)
            except (SyntaxError, ValueError):
                continue
            out.append((name, args))
        return out

    def count_complete(self, text: str) -> int:
        return len(_py_calls(self._inner(self.split(text)[1])))

    def cut_after(self, text: str, n: int) -> str:
        free, part = self.split(text)
        inner = self._inner(part)
        spans = _py_calls(inner)
        if len(spans) <= n:
            return text
        return free + self.opener + "[" + ", ".join(inner[a:b].strip() for a, b in spans[:n]) + "]" + self.closer


_MC_CALL = re.compile(r'<function name="([^"]+)">(.*?)</function>', re.S)
_MC_PARAM = re.compile(r'<param name="([^"]+)">(?:<!\[CDATA\[(.*?)\]\]>|(.*?))</param>', re.S)


class MiniCPMXML(ToolFormat):
    """MiniCPM5: ``<function name="NAME"><param name="P">V</param>...</function>``, a call per line; a value
    holding <, & or a newline in a CDATA block, as the template writes it. Values are text, typed by the
    tool's schema like Qwen's XML values. Without it the model got the fallback (hermes) form, never
    wrote a call in OpenCode, and described the commands it would run instead (0 of 13 tasks)."""

    name = "minicpm_xml"
    opener = '<function name="'
    closer = "</function>"

    def call(self, names: List[str]) -> str:
        from .oai import PARAM_RE_

        # CDATA holds any text without "]]>": a run of "]" never followed by ">" (not_containing wants a
        # literal whose first character does not come back)
        cdata = "([^\\]]|\\]([^\\]]|\\]+[^\\]>]))*\\]*"
        value = "(<!\\[CDATA\\[" + cdata + "\\]\\]>|[^<&\\n]*)"
        return '<function name="' + _alts(names) + '">(<param name="' + PARAM_RE_ + '">' + value + "</param>)*</function>"

    def parse_calls(self, part: str) -> List[Tuple[str, dict]]:
        out = []
        for m in _MC_CALL.finditer(part):
            out.append((m.group(1), {p.group(1): p.group(2) if p.group(2) is not None else p.group(3)
                                     for p in _MC_PARAM.finditer(m.group(2))}))
        return out


_FL_CALL = re.compile(r"<tool_call>([^<\n]+)")
_FL_ARG = re.compile(r"\s*<arg_key>([^<]*)</arg_key>\s*<arg_value>")
_FL_END = re.compile(r"\s*</tool_call>")


def _flint_value(schema: Optional[dict]) -> str:
    """A parameter value as Flint's template writes it: a string as it is (any text without "</arg_value>"), any
    other value as JSON; typed where the schema says what it is."""
    from .oai import _types, not_containing

    free = not_containing("</arg_value>")
    if not isinstance(schema, dict) or not schema:
        return free
    if isinstance(schema.get("enum"), list) and schema["enum"]:
        return "(" + "|".join(re.escape(v if isinstance(v, str) else json.dumps(v)) for v in schema["enum"]) + ")"
    types = _types(schema)
    if not types or "string" in types:
        return free
    alts = []
    if "integer" in types:
        alts.append(r"-?(0|[1-9][0-9]*)")
    if "number" in types:
        alts.append(_JNUM)
    if "boolean" in types:
        alts.append("(true|false)")
    if "null" in types:
        alts.append("null")
    sp = r"[ ]?"
    inner = _json_value(2, sp)
    if "array" in types:
        alts.append(r"\[" + sp + "(" + inner + "(" + sp + "," + sp + inner + ")*)?" + sp + r"\]")
    if "object" in types:
        alts.append(r"\{" + sp + "(" + _JSTR + sp + ":" + sp + inner + "(" + sp + "," + sp + _JSTR + sp + ":" + sp + inner
                    + ")*)?" + sp + r"\}")
    return "(" + "|".join(alts) + ")" if alts else free


def _flint_calls(part: str) -> List[Tuple[str, dict, int]]:
    """The complete calls in a calls part: (name, raw values, end). A value runs to its "</arg_value>", which the
    grammar keeps out of values, so it may hold "</tool_call>" (a test fixture, documentation); a call cut before
    its "</tool_call>" is not a call."""
    out, pos = [], 0
    while True:
        m = _FL_CALL.search(part, pos)
        if not m:
            return out
        j, args = m.end(), {}
        while True:
            a = _FL_ARG.match(part, j)
            if not a:
                break
            k = part.find("</arg_value>", a.end())
            if k < 0:
                return out
            args.setdefault(a.group(1).strip(), part[a.end():k])  # a repeated key: the first
            j = k + len("</arg_value>")
        e = _FL_END.match(part, j)
        if e is None:  # not a call the grammar writes: skip this opener
            pos = m.end()
            continue
        out.append((m.group(1).strip(), args, e.end()))
        pos = e.end()


class FlintXML(ToolFormat):
    """Recursive's Flint: ``<tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value>...</tool_call>``, calls
    back to back. The template writes a string value as it is and any other value as JSON; values are typed by
    the tool's schema when parsed, like Qwen's XML values. Flint opens a ``<think>`` block itself at the start of
    a reply (the template has no switch). Without this the template's ``<tool_call>`` made it the hermes form,
    and the grammar held Flint to JSON calls it was not trained to write."""

    name = "flint_xml"
    opener = "<tool_call>"
    closer = "</tool_call>"
    opens_thinking = True

    def thought_regex(self) -> str:
        from .oai import not_containing

        return "(<think>" + not_containing(self.think_close) + "</think>\\n*)?"

    def free_text(self) -> str:
        from .oai import not_containing

        # a thought block only opens the reply (see reply_regex); its markers are never content
        return not_containing(self.opener, self.think_open, self.think_close)

    def call(self, names: List[str]) -> str:
        from .oai import PARAM_RE_, not_containing

        arg = "<arg_key>" + PARAM_RE_ + "</arg_key><arg_value>" + not_containing("</arg_value>") + "</arg_value>"
        return "<tool_call>" + _alts(names) + "(" + arg + ")*</tool_call>"

    def calls(self, call: str, many: bool, at_least_one: bool) -> str:
        return call + ("(\\n?" + call + ")*" if self.multi and many else "")

    typed = True  # (oai.reply_regex hands it the tools' schemas when the server types tool calls)

    def typed_call(self, specs: List[dict]) -> str:
        """One call of one of ``specs`` with its parameters fixed: in the schema's order, the required ones present,
        each value of its type. The grammar then writes a parameter's name itself, so a model cannot write ``path``
        where the tool says ``filePath`` (mlx-community's Flint card: 41 of 85 OpenCode calls failed so on mlx-vlm
        0.7.10), and the names are forced text, fed with the token before them in one pass."""
        from .oai import param_schemas, tool_specs

        out = []
        for t in tool_specs(specs):
            fn = t["function"]
            params = param_schemas(fn.get("parameters"))
            req = fn["parameters"].get("required") if isinstance(fn.get("parameters"), dict) else None
            required = {r for r in req if isinstance(r, str)} if isinstance(req, list) else set()
            body = ""
            for p, sc in params.items():
                if "<" in p or "\n" in p:
                    continue  # (a name the model could not write between the tags)
                piece = "<arg_key>" + re.escape(p) + "</arg_key><arg_value>" + _flint_value(sc) + "</arg_value>"
                body += piece if p in required else "(" + piece + ")?"
            out.append("<tool_call>" + re.escape(fn["name"]) + body + "</tool_call>")
        return "(" + "|".join(out) + ")"

    def reply_regex(self, names, tool_choice="auto", thinking=False, preamble=True, parallel=True, specs=None):
        call = None
        if specs:
            def call(chosen):
                return self.typed_call([t for t in specs if (t.get("function") or t).get("name") in chosen])
        body = super().reply_regex(names, tool_choice, False, preamble, parallel, call=call)
        return None if body is None else self.thought_regex() + body

    def split(self, text: str) -> Tuple[str, str]:
        """(free text, the calls part) after the thought block a reply may open with: a call the model thinks
        about is not a call (streaming counted it as one)."""
        s = text.lstrip()
        if s.startswith(self.think_open):
            j = s.find(self.think_close)
            if j < 0:
                return text, ""
            head = text[: len(text) - len(s) + j + len(self.think_close)]
            free, part = super().split(text[len(head):])
            return head + free, part
        return super().split(text)

    def parse_calls(self, part: str) -> List[Tuple[str, dict]]:
        return [(name, args) for name, args, _ in _flint_calls(part)]

    def count_complete(self, text: str) -> int:
        return len(_flint_calls(self.split(text)[1]))

    def cut_after(self, text: str, n: int) -> str:
        free, part = self.split(text)
        calls = _flint_calls(part)
        return text if len(calls) <= n else free + part[: calls[n - 1][2]]


_INK_MSG = "<|message_model|>"
_INK_END = "<|end_message|>"
_INK_CALL = re.compile(r"<\|message_model\|>([^<]*)<\|content_invoke_tool_json\|>")


def _ink_value(schema, depth: int = 0) -> str:
    """A JSON value of the schema's type, compact: a string, a number, an enum's values, a list of its items' type;
    any JSON value where the schema does not say (or says an object: its keys are the model's)."""
    from .oai import _types

    free = _json_value(3 - depth, "")
    if not isinstance(schema, dict) or not schema:
        return free
    if isinstance(schema.get("enum"), list) and schema["enum"]:
        return "(" + "|".join(re.escape(json.dumps(v, ensure_ascii=False, separators=(",", ":"))) for v in schema["enum"]) + ")"
    types = _types(schema)
    if not types or "object" in types:
        return free
    alts = []
    if "string" in types:
        alts.append(_JSTR)
    if "number" in types:
        alts.append(_JNUM)
    elif "integer" in types:
        alts.append(r"-?(0|[1-9][0-9]*)")
    if "boolean" in types:
        alts.append("(true|false)")
    if "null" in types:
        alts.append("null")
    if "array" in types:
        item = _ink_value(schema.get("items"), depth + 1) if depth < 2 else _json_value(0, "")
        alts.append(r"\[(" + item + "(," + item + r")*)?\]")
    if not alts:
        return free
    return alts[0] if len(alts) == 1 else "(" + "|".join(alts) + ")"


def _ink_members(pieces, i: int, started: bool) -> str:
    """The members of a JSON object from ``pieces[i:]`` ((its regex, whether it must be there) each), in their
    order with commas between those present; ``started``: one is written already."""
    if i == len(pieces):
        return ""
    rx, must = pieces[i]
    if started:
        return ("," + rx if must else "(," + rx + ")?") + _ink_members(pieces, i + 1, True)
    if must:
        return rx + _ink_members(pieces, i + 1, True)
    return "(" + rx + _ink_members(pieces, i + 1, True) + "|" + _ink_members(pieces, i + 1, False) + ")"


class Inkling(ToolFormat):
    """Thinking Machines' Inkling 2: a reply is messages back to back, each ``<|message_model|>``, a content marker,
    the body and ``<|end_message|>``: its reasoning (``<|content_thinking|>``, which the model opens itself, at any
    effort), its text (``<|content_text|>``) and its calls (``<|message_model|>NAME<|content_invoke_tool_json|>
    {"name":"NAME","args":{...}}``, compact JSON). Without this the reply's markers were its content."""

    name = "inkling"
    opener = _INK_END  # (of a reply's text: what ends the text message; calls, if any, follow it)
    closer = _INK_END
    args_key = "args"
    think_open, think_close = _INK_MSG + "<|content_thinking|>", _INK_END
    opens_thinking = True
    text_open = _INK_MSG + "<|content_text|>"  # (ReplyStream: the reply's text starts after it)
    bare_start = _INK_MSG  # a reply that goes straight to its calls
    replay_raw = False  # (the template writes a turn's calls itself, from their parsed arguments)

    def prepare(self, msgs, tools):
        """The template takes a call's arguments as an object and raises on OpenAI's JSON string."""
        out = []
        for m in msgs:
            if m.get("role") == "assistant" and m.get("tool_calls"):
                calls = []
                for c in m["tool_calls"]:
                    fn = dict(c.get("function") or {})
                    if isinstance(fn.get("arguments"), str):
                        try:
                            fn["arguments"] = json.loads(fn["arguments"] or "{}")
                        except ValueError:
                            fn["arguments"] = {}
                    if not isinstance(fn.get("arguments"), dict):
                        fn["arguments"] = {}
                    calls.append({**c, "function": fn})
                m = {**m, "tool_calls": calls}
            out.append(m)
        return out, (tools or None)

    def thought_regex(self) -> str:
        from .oai import not_containing

        return "(" + re.escape(self.think_open) + not_containing(_INK_END, _INK_MSG) + re.escape(_INK_END) + ")?"

    def free_text(self) -> str:
        from .oai import not_containing

        return re.escape(self.text_open) + not_containing(_INK_END, _INK_MSG) + re.escape(_INK_END)

    def call(self, names: List[str]) -> str:
        # (the name twice, header and JSON: the JSON's is the call's; one grammar of the arguments for all names)
        return (re.escape(_INK_MSG) + _alts(names) + re.escape("<|content_invoke_tool_json|>") + r'\{"name":"' + _alts(names)
                + '","args":' + json_args_regex("") + r"\}" + re.escape(_INK_END))

    typed = True  # (oai.reply_regex hands it the tools' schemas)
    typed_default = True  # typed calls without the server's --typed-tools

    def typed_call(self, specs: List[dict]) -> str:
        """One call of one of ``specs`` with its arguments fixed: the tool's parameters sorted by name, the
        required ones present, each value of its type, and the name in the JSON the header's. Everything from the
        name to the first value, and from one value to the next, is forced text then: fed in one pass with the token
        before it (12 ms a token where a sampled one is 30), and a call cannot name a parameter the tool has not.

        Sorted, because the model's template writes an earlier turn's arguments so (``dictsort``), and the model,
        left to itself, writes them so too (``content`` before ``path``). In the schema's order a reply was not what
        the next request held in its place: the agent's whole step was read again, where the finished row's state
        was there to go on from."""
        from .oai import param_schemas, tool_specs

        out = []
        for t in tool_specs(specs):
            fn = t["function"]
            params = param_schemas(fn.get("parameters"))
            req = fn["parameters"].get("required") if isinstance(fn.get("parameters"), dict) else None
            required = {r for r in req if isinstance(r, str)} if isinstance(req, list) else set()
            pieces = [(re.escape(json.dumps(p, ensure_ascii=False)) + ":" + _ink_value(sc), p in required)
                      for p, sc in sorted(params.items())]
            args = r"\{" + _ink_members(pieces, 0, False) + r"\}" if pieces else json_args_regex("")
            name = re.escape(fn["name"])
            out.append(re.escape(_INK_MSG) + name + re.escape("<|content_invoke_tool_json|>") + r'\{"name":"' + name
                       + '","args":' + args + r"\}" + re.escape(_INK_END))
        return "(" + "|".join(out) + ")"

    def calls(self, call: str, many: bool, at_least_one: bool) -> str:
        return call + ("(" + call + ")*" if self.multi and many else "")

    restores = True  # (the server hands restore() a turn with calls and the reply it parsed them from)

    def restore(self, msg: dict, raw: str) -> dict:
        """An assistant turn a client sent back, as the reply it came from was written: with its reasoning, which
        clients drop (the template writes an earlier turn's), its text to the character, and the calls' arguments in
        the reply's own nesting. The turn then renders to the reply's text, and the request goes on from the finished
        row. The client's turn as it is where its calls are no longer the reply's."""
        i, thought, text = 0, None, None
        if raw.startswith(self.think_open):
            j = raw.find(_INK_END, len(self.think_open))
            if j < 0:
                return msg
            thought, i = raw[len(self.think_open):j], j + len(_INK_END)
        if raw.startswith(self.text_open, i):
            j = raw.find(_INK_END, i + len(self.text_open))
            if j < 0:
                return msg
            text, i = raw[i + len(self.text_open):j], j + len(_INK_END)
        calls = self.parse_calls(raw[i:])
        sent = [(c.get("function") or {}).get("name") for c in msg.get("tool_calls") or []]
        args = [(c.get("function") or {}).get("arguments") for c in msg.get("tool_calls") or []]
        if not calls or [n for n, _ in calls] != sent or [a for _, a in calls] != args:
            return msg
        if (msg.get("content") or "").strip() != (text or "").strip():
            return msg
        given = msg.get("reasoning_content")
        if isinstance(given, str) and given.strip() and given.strip() != (thought or "").strip():
            return msg
        out = {**msg, "content": text or "",
               "tool_calls": [{**c, "function": {**(c.get("function") or {}), "arguments": a}}
                              for c, (_, a) in zip(msg["tool_calls"], calls)]}
        out.pop("reasoning_content", None)
        if thought:
            out["reasoning_content"] = thought
        return out

    def reply_regex(self, names, tool_choice="auto", thinking=False, preamble=True, parallel=True, call=None, specs=None):
        if not names:
            return None
        text = self.free_text()
        if tool_choice == "none":
            return self.thought_regex() + text
        chosen = names
        if isinstance(tool_choice, dict):
            fn = (tool_choice.get("function") or {}).get("name") or tool_choice.get("name")
            chosen = [fn] if fn in names else names
        one = self.typed_call([t for t in specs if (t.get("function") or t).get("name") in chosen]) if specs else self.call(chosen)
        calls = self.calls(one, many=parallel and not isinstance(tool_choice, dict), at_least_one=True)
        if tool_choice == "required" or isinstance(tool_choice, dict):
            return self.thought_regex() + ("(" + text + ")?" if preamble else "") + calls
        return self.thought_regex() + "(" + text + "(" + calls + ")?|" + calls + ")"

    def split(self, text: str) -> Tuple[str, str]:
        """(the text messages' bodies, the calls) of a reply after its reasoning."""
        m = _INK_CALL.search(text)
        head, part = (text, "") if m is None else (text[: m.start()], text[m.start():])
        # a ``<|message_model|>`` left in the head opened a message the reply was cut in (a max_tokens of one
        # ended the turn at the marker, which was then the reply's whole content, shown raw to the client)
        return head.replace(self.text_open, "").replace(_INK_MSG, "").replace(_INK_END, ""), part

    def parse_calls(self, part: str) -> List[Tuple[str, dict]]:
        out = []
        for m in _INK_CALL.finditer(part):
            obj, _ = _json_object_at(part, m.end())
            if isinstance(obj, dict) and (obj.get("name") or m.group(1)):
                out.append((str(obj.get("name") or m.group(1)), _args_of(obj, self.args_key)))
        return out

    def count_complete(self, text: str) -> int:
        part = self.split(text)[1]
        return sum(1 for m in _INK_CALL.finditer(part) if _INK_END in part[m.end():])

    def cut_after(self, text: str, n: int) -> str:
        m = _INK_CALL.search(text)
        if m is None:
            return text
        i = m.start()
        for _ in range(n):
            j = text.find(_INK_END, i)
            if j < 0:
                return text
            i = j + len(_INK_END)
        return text[:i]


_MUSE_MSG = "<|start|>assistant"
_MUSE_END = "<|eom|>"
# a message's header, as the model writes it: the first after the prompt's own "<|start|>assistant", the others whole
_MUSE_HEAD = re.compile(r"(?:<\|start\|>assistant)?[ ]?to=([^<\n]*)<\|message\|>")
_MUSE_CUT = re.compile(r"[ ]?(<\|start\|>(assistant)?[ ]?)?(t|to|to=[^<\n]{0,80}(<[|a-z]{0,8})?)?|[ ]?<(\|(s(t(a(rt?)?)?)?)?)?")
_MUSE_INVOKE = re.compile(r'<atem:invoke name="([^"]*)">\n?')
_MUSE_PARAM = re.compile(r'<atem:parameter name="([^"]*)">')
_MUSE_SPEAKS = ("user", "commentary")  # recipients whose messages are the reply's text


def _muse_unescape(s: str) -> str:
    """A name the template escaped for an attribute (``esc_attr``), back."""
    return s.replace("&quot;", '"').replace("&#39;", "'").replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")


def _muse_messages(text: str) -> List[Tuple[str, str, int, int, bool]]:
    """The messages of a reply: (recipient, body, start, end, closed). A reply is messages back to back, each
    ``<|start|>assistant to=RECIPIENT<|message|>BODY`` and ``<|eom|>`` (the turn goes on) or the end of the turn
    (``<|eot|>``, the model's stop token); the first one's ``<|start|>assistant`` is the prompt's. Text before a
    first header (a reply cut inside it, or none at all) is a message to the user."""
    text = text[: -len("<|eot|>")] if text.endswith("<|eot|>") else text
    out, i = [], 0
    lead = len(text) - len(text.lstrip())
    while i < len(text):
        m = _MUSE_HEAD.match(text, i if i else lead)
        if m is None:
            j = text.find(_MUSE_END, i)
            if j < 0 and _MUSE_CUT.fullmatch(text[i:]):
                break  # (a reply cut inside a header: the token limit ended it there, and the header was its content)
            out.append(("user", text[i:] if j < 0 else text[i:j], i, len(text) if j < 0 else j + len(_MUSE_END), j >= 0))
            i = len(text) if j < 0 else j + len(_MUSE_END)
            continue
        j = text.find(_MUSE_END, m.end())
        end = len(text) if j < 0 else j + len(_MUSE_END)
        out.append((m.group(1).strip(), text[m.end():] if j < 0 else text[m.end():j], i, end, j >= 0))
        i = end
    return out


class MuseGlimmer(ToolFormat):
    """Meta's Muse Glimmer 1.5: a reply is messages back to back, each to a recipient: ``to=self`` its reasoning
    (which the model writes at every effort), ``to=user`` the answer that ends the turn, ``to=commentary`` text
    before its calls, and ``to=NAME`` a call of the tool NAME, ``<atem:function_calls>`` with one ``<atem:invoke
    name="NAME">`` of ``<atem:parameter name="P">V</atem:parameter>`` lines. A message ends with ``<|eom|>`` when the
    turn goes on and with the stop token when it does not. Without this the reply's headers were its content."""

    name = "muse_glimmer"
    opener = _MUSE_END  # (of a reply's text: what ends a message that is not the turn's last; calls may follow it)
    closer = "</atem:function_calls>"
    think_open, think_close = "to=self<|message|>", _MUSE_END
    opens_thinking = True
    text_open = _MUSE_MSG + " to=user<|message|>"
    answer_open = " to=user<|message|>"  # the answer's header after the prompt's own "<|start|>assistant" (server.py)
    bare_start = _MUSE_MSG  # after the reasoning, a message that is not the answer: commentary or a call, held back
    replay_raw = False  # (the template writes a turn's calls itself, from their parsed arguments)

    prepare = None  # (set below: Inkling's, the template takes a call's arguments as an object too)

    def message_at(self, head: str) -> Tuple[Optional[str], int]:
        """What starts at ``head``, where a reply's content may begin (oai.ReplyStream): ("text", the header's
        length) for the answer, ("tool", 0) for any other message (held back until the reply is whole), ("wait", 0)
        while the header is not all there, (None, 0) for text without a header."""
        m = _MUSE_HEAD.match(head, len(head) - len(head.lstrip(" ")))
        if m is not None:
            return ("text", m.end()) if m.group(1).strip() == "user" else ("tool", 0)
        body = head.lstrip(" ")
        for start in (_MUSE_MSG, "to="):
            if start.startswith(body) or (body.startswith(start) and "<|message|>" not in body and "\n" not in body
                                          and len(body) < 200):
                return "wait", 0
        return None, 0

    def reply_regex(self, names, tool_choice="auto", thinking=False, preamble=True, parallel=True, call=None, specs=None):
        return None  # (the model writes its calls in its own form, which parse_calls reads: no grammar for them yet)

    def split(self, text: str) -> Tuple[str, str]:
        """(the text of the messages to the user, the calls) of a reply after its reasoning. More reasoning between
        them is neither."""
        said, calls = [], ""
        for to, body, a, b, _ in _muse_messages(text):
            if "<atem:invoke" in body and to not in ("self",) + _MUSE_SPEAKS:
                calls += text[a:b]
            elif to in _MUSE_SPEAKS:
                said.append(body)
        return "\n\n".join(t for t in said if t.strip()), calls

    def _calls(self, part: str) -> List[Tuple[str, dict, int]]:
        """(name, arguments, end) of each whole call in ``part``. A value runs to its ``</atem:parameter>``."""
        out = []
        for to, body, a, b, _ in _muse_messages(part):
            m = _MUSE_INVOKE.search(body)
            if m is None or "</atem:invoke>" not in body[m.end():]:
                continue
            args, j = {}, m.end()
            while True:
                pm = _MUSE_PARAM.match(body, j)
                if pm is None:
                    break
                k = body.find("</atem:parameter>", pm.end())
                if k < 0:
                    break
                args.setdefault(_muse_unescape(pm.group(1)), body[pm.end():k])
                j = k + len("</atem:parameter>")
                j += body.startswith("\n", j)
            out.append((_muse_unescape(m.group(1)) or to, args, b))
        return out

    def parse_calls(self, part: str) -> List[Tuple[str, dict]]:
        return [(name, args) for name, args, _ in self._calls(part)]

    def count_complete(self, text: str) -> int:
        return len(self._calls(self.split(text)[1]))

    def cut_after(self, text: str, n: int) -> str:
        done = 0
        for to, body, a, b, _ in _muse_messages(text):
            if "<atem:invoke" in body and to not in ("self",) + _MUSE_SPEAKS and "</atem:invoke>" in body:
                done += 1
                if done == n:
                    return text[:b]
        return text


MuseGlimmer.prepare = Inkling.prepare


class Llama3JSON(ToolFormat):
    """Llama 3.x: a call is the whole reply, ``{"name": ..., "parameters": {...}}``;
    the template accepts one call per assistant turn."""

    name = "llama3_json"
    opener = "{"
    closer = ""
    multi = False
    args_key = "parameters"

    def free_text(self) -> str:
        # anything that does not start with "{" or with <|python_tag|> (which opens a call)
        return "([^{<](.|\\n)*|<([^|]|\\|[^p])(.|\\n)*|<|<\\|)?"

    def call(self, names: List[str]) -> str:
        return "(<\\|python_tag\\|>)?\\{\"name\": \"" + _alts(names) + "\", \"parameters\": " + json_args_regex() + "\\}"

    def reply_regex(self, names: List[str], tool_choice: Any = "auto", thinking: bool = False, preamble: bool = True,
                    parallel: bool = True) -> Optional[str]:
        if not names:
            return None
        if tool_choice == "none":
            return self.free_text()
        chosen = names
        if isinstance(tool_choice, dict):
            fn = (tool_choice.get("function") or {}).get("name") or tool_choice.get("name")
            chosen = [fn] if fn in names else names
        call = self.call(chosen)
        if tool_choice == "required" or isinstance(tool_choice, dict):
            return call
        return "(" + call + "|" + self.free_text() + ")"

    def split(self, text: str) -> Tuple[str, str]:
        s = text.lstrip()
        if s.startswith("<|python_tag|>"):
            s = s[len("<|python_tag|>"):].lstrip()
        if s.startswith("{"):
            return "", s
        # Small Llamas sometimes announce the call first ("Here is the JSON for a function
        # call: {...}"): a call that parses after such a preamble is still a call.
        i = text.rfind('{"name"')
        if i > 0:
            obj, end = _json_object_at(text, i)
            if isinstance(obj, dict) and obj.get("name") and isinstance(obj.get("parameters", obj.get("arguments")), dict) \
                    and not text[end:].strip().strip("`").strip():
                return re.sub(r"`{3}\w*\s*$", "", text[:i].rstrip()).rstrip(), text[i:]
        return text, ""

    def parse_calls(self, part: str) -> List[Tuple[str, dict]]:
        obj, _ = _json_object_at(part, 0)
        if isinstance(obj, dict) and obj.get("name"):
            return [(str(obj["name"]), _args_of(obj, "parameters"))]
        return []

    def prepare(self, msgs, tools):
        out = []
        for m in msgs:
            if m["role"] == "tool":
                # the template writes a string result as a JSON-quoted string; a JSON result as JSON
                try:
                    v = json.loads(m.get("content") or "")
                    if isinstance(v, (dict, list)):
                        m = dict(m, content=v)
                except ValueError:
                    pass
            if m["role"] == "assistant" and len(m.get("tool_calls") or []) > 1:
                # the template raises on several calls in one turn: one turn per call
                for tc in m["tool_calls"]:
                    out.append({"role": "assistant", "content": "", "tool_calls": [tc]})
                continue
            if m["role"] == "assistant" and "tool_calls" in m and not m["tool_calls"]:
                m = {k: v for k, v in m.items() if k != "tool_calls"}  # any "tool_calls" key selects the call branch
            out.append(m)
        return out, (tools or None)


class MistralV3(ToolFormat):
    """Mistral 7B v0.3: ``[TOOL_CALLS] [{"name": ..., "arguments": {...}}, ...]``;
    tool-call ids are nine letters and digits (the template checks)."""

    name = "mistral"
    opener = "[TOOL_CALLS]"
    closer = ""
    # the templates count an assistant turn without tool_calls in their role
    # alternation: calls replayed as text would break a chain of calls
    replay_raw = False

    def call(self, names):
        return "\\{\"name\": \"" + _alts(names) + "\", \"arguments\": " + json_args_regex() + "\\}"

    def calls(self, call, many, at_least_one):
        inner = call + ("(, " + call + ")*" if self.multi and many else "")
        return "\\[TOOL_CALLS\\] \\[" + inner + "\\]"

    def free_text(self):
        # free text neither starts with "[" nor holds a call: the model's calls start the reply
        from .oai import not_containing

        return "([^\\[]" + not_containing(self.opener) + ")?"

    def reply_regex(self, names, tool_choice="auto", thinking=False, preamble=True, parallel=True):
        if not names:
            return None
        if tool_choice == "none":
            return self.free_text()
        chosen = names
        if isinstance(tool_choice, dict):
            fn = (tool_choice.get("function") or {}).get("name") or tool_choice.get("name")
            chosen = [fn] if fn in names else names
        calls = self.calls(self.call(chosen), many=parallel and not isinstance(tool_choice, dict), at_least_one=True)
        if tool_choice == "required" or isinstance(tool_choice, dict):
            return calls
        return "(" + calls + "|" + self.free_text() + ")"

    def split(self, text):
        s = text.lstrip()
        return ("", s) if s.startswith(self.opener) else (text, "")

    def parse_calls(self, part):
        i = part.find("[", len(self.opener))
        obj, _ = _json_object_at(part, i) if i >= 0 else (None, 0)
        out = []
        for c in obj if isinstance(obj, list) else []:
            if isinstance(c, dict) and c.get("name"):
                out.append((str(c["name"]), _args_of(c, "arguments")))
        return out

    def new_id(self):
        return uuid.uuid4().hex[:9]

    legacy = False  # the older template: roles "tool_calls" / "tool_results", no system role

    def prepare(self, msgs, tools):
        msgs = _merge_users(msgs)
        if not self.legacy:
            return _mistral_ids(msgs), (tools or None)
        out: List[dict] = []
        system = ""
        for m in msgs:
            role, content = m["role"], m.get("content") or ""
            if role == "system":
                system += (("\n\n" if system else "") + content)
                continue
            if role == "user" and system and not any(x["role"] == "user" for x in out):
                content = system + "\n\n" + content  # the template drops system turns; the first user turn keeps the prefix stable
            if role == "assistant" and m.get("tool_calls"):
                if content.strip():
                    out.append({"role": "assistant", "content": content})
                calls = [{"name": tc["function"]["name"], "arguments": tc["function"]["arguments"]} for tc in m["tool_calls"]]
                out.append({"role": "tool_calls", "content": " " + json.dumps(calls, ensure_ascii=False)})
                continue
            if role == "assistant" and content.lstrip().startswith(self.opener):  # the model's own reply, replayed verbatim
                out.append({"role": "tool_calls", "content": content.lstrip()[len(self.opener):]})
                continue
            if role == "tool":
                try:
                    body = json.loads(content)
                except ValueError:
                    body = content
                out.append({"role": "tool_results", "content": " " + json.dumps({"content": body}, ensure_ascii=False)})
                continue
            out.append({"role": role, "content": content})
        return out, (tools or None)


class MistralV11(MistralV3):
    """Ministral 3, Devstral, Mistral Small 3.2+: ``[TOOL_CALLS]NAME[ARGS]{...}`` per call,
    after the turn's text (the template writes an assistant turn as its content, then its calls)."""

    name = "mistral_v11"

    def free_text(self):
        from .oai import not_containing

        return not_containing(self.opener)

    def reply_regex(self, names, tool_choice="auto", thinking=False, preamble=True, parallel=True):
        return ToolFormat.reply_regex(self, names, tool_choice, thinking, preamble, parallel)

    def split(self, text):
        return ToolFormat.split(self, text)

    def call(self, names):
        return "\\[TOOL_CALLS\\]" + _alts(names) + "\\[ARGS\\]" + json_args_regex()

    def calls(self, call, many, at_least_one):
        return call + ("(" + call + ")*" if self.multi and many else "")

    def parse_calls(self, part):
        out = []
        for chunk in part.split(self.opener)[1:]:
            name, sep, rest = chunk.partition("[ARGS]")
            obj, _ = _json_object_at(rest, 0) if sep else (None, 0)
            if name.strip() and isinstance(obj, dict):  # arguments that are not a whole object: a cut call, not {}
                out.append((name.strip(), obj))
        return out

    def count_complete(self, text):
        return len(self.parse_calls(self.split(text)[1]))


def _merge_users(msgs: List[dict]) -> List[dict]:
    """Turns as Mistral templates take them: they raise on two user turns in a
    row (OpenCode's title request sends two), on two assistant turns in a row
    and on an assistant turn with neither text nor calls (smolagents sends one
    before its "Calling tools:" turn). Such turns are merged or dropped."""
    out: List[dict] = []
    for m in msgs:
        text = m.get("content")
        if m.get("role") == "assistant" and not m.get("tool_calls") and not (text or "").strip():
            continue
        prev = out[-1] if out else None
        if prev is not None and m.get("role") in ("user", "assistant") and prev.get("role") == m["role"] \
                and not m.get("tool_calls") and not prev.get("tool_calls") \
                and isinstance(text, str) and isinstance(prev.get("content"), str):
            out[-1] = dict(prev, content=prev["content"] + "\n\n" + text)
        else:
            out.append(m)
    return out


def _mistral_ids(msgs: List[dict]) -> List[dict]:
    """Tool-call ids as Mistral templates require (nine letters and digits), and an
    assistant turn between tool results and a following user turn where the
    templates' alternation check needs one (they count user turns and assistant
    turns without tool_calls, and raise "roles must alternate"; agents such as
    OpenCode send user turns after tool results). A call replayed as the model's
    own text is an assistant turn without tool_calls, so it already counts."""
    def nine(i: str) -> str:
        s = re.sub(r"[^A-Za-z0-9]", "", i or "")
        return (s[-9:] if len(s) >= 9 else (s + "0" * 9)[:9]) or "000000000"

    out = []
    counted = None  # the role of the last turn the alternation check counts
    for m in msgs:
        m = dict(m)
        if m.get("tool_calls"):
            m["tool_calls"] = [dict(tc, id=nine(tc.get("id"))) for tc in m["tool_calls"]]
        if m.get("role") == "tool":
            m["tool_call_id"] = nine(m.get("tool_call_id"))
        if m.get("role") == "user" and out and out[-1].get("role") == "tool" and counted == "user":
            out.append({"role": "assistant", "content": "Done."})
        if m.get("role") == "user" or (m.get("role") == "assistant" and not m.get("tool_calls")):
            counted = m["role"]
        out.append(m)
    return out


FALLBACK_INSTRUCTIONS = """# Tools

You may call functions to assist with the user query. You are provided with function signatures within <tools></tools> XML tags:
<tools>
{tools}
</tools>

To call a function, end your reply with a json object with the function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{{"name": <function-name>, "arguments": <args-json-object>}}
</tool_call>
Call one function per reply. Its result comes back to you inside <tool_response></tool_response> tags; read it before you decide the next step."""


class Fallback(Hermes):
    """For templates that do not render tools: the tools go into the system
    prompt in the hermes form, earlier calls are written as the model wrote
    them and results come back as user turns; consecutive turns of one role
    are merged (templates such as Gemma's require alternation)."""

    name = "fallback"
    native_tools = False
    multi = False  # a model without tool training chains dependent calls blindly when it may write several
    # A model without tool training often writes its call as a JSON block at the end
    # of the reply instead (Gemma 3: ```tool_call {...}```, ```json {"tool_call": {...}}```):
    # such a call counts when it names an offered tool (oai.parse_reply checks the name).
    loose_calls = True
    _FENCE = re.compile(r"```[\w-]*[ \t]*\n?(\{.*\})\s*```\s*$", re.S)

    @staticmethod
    def _loose(obj) -> Optional[Tuple[str, dict]]:
        """(name, arguments) of a call-like JSON object, or None."""
        if not isinstance(obj, dict):
            return None
        for wrap in ("tool_call", "function_call", "call"):
            if isinstance(obj.get(wrap), dict) and len(obj) == 1:
                obj = obj[wrap]
        name = obj.get("name") or obj.get("tool") or obj.get("tool_name")
        if not isinstance(name, str) and isinstance(obj.get("function"), dict):
            obj = obj["function"]
            name = obj.get("name")
        if not isinstance(name, str) or not name:
            return None
        args = next((obj[k] for k in ("arguments", "parameters", "args", "input") if k in obj), {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                return None
        return (name, args) if isinstance(args, dict) else None

    def split(self, text: str) -> Tuple[str, str]:
        free, part = super().split(text)
        if part:
            return free, part
        m = self._FENCE.search(text)
        if m is not None:  # a fenced JSON call ends the reply
            obj, end = _json_object_at(text, m.start(1))
            if end == m.end(1) and self._loose(obj) is not None:
                return text[:m.start()].rstrip(), text[m.start():]
        s = text.lstrip()
        if s.startswith("{"):  # the whole reply is a JSON call
            obj, end = _json_object_at(s, 0)
            if not s[end:].strip() and self._loose(obj) is not None:
                return "", s
        return text, ""

    def parse_calls(self, part: str) -> List[Tuple[str, dict]]:
        if part.startswith(self.opener):
            return super().parse_calls(part)
        i = part.find("{")
        obj, _ = _json_object_at(part, i) if i >= 0 else (None, 0)
        call = self._loose(obj)
        return [call] if call else []

    def prepare(self, msgs, tools):
        out: List[dict] = []
        if tools:
            spec = "\n".join(json.dumps(t, ensure_ascii=False) for t in tools)
            text = FALLBACK_INSTRUCTIONS.format(tools=spec)
            if msgs and msgs[0]["role"] == "system":
                msgs = [{"role": "system", "content": msgs[0]["content"] + "\n\n" + text}] + msgs[1:]
            else:
                msgs = [{"role": "system", "content": text}] + list(msgs)
        for m in msgs:
            role, content = m["role"], m.get("content") or ""
            if role == "assistant" and m.get("tool_calls"):
                calls = "\n".join("<tool_call>\n" + json.dumps({"name": tc["function"]["name"], "arguments": tc["function"]["arguments"]},
                                                              ensure_ascii=False) + "\n</tool_call>" for tc in m["tool_calls"])
                content = (content + "\n" if content else "") + calls
                m = {"role": "assistant", "content": content}
            elif role == "tool":
                m = {"role": "user", "content": "<tool_response>\n" + content + "\n</tool_response>"}
            else:
                m = {"role": role, "content": content}
            if out and out[-1]["role"] == m["role"] and m["role"] != "system":
                out[-1] = {"role": m["role"], "content": out[-1]["content"] + "\n" + m["content"]}
            else:
                out.append(m)
        return out, None


Q = '<|"|>'  # Gemma 4's string quote token


def _gemma_value(depth: int = 2) -> str:
    """A Gemma 4 argument value: a <|"|>-quoted string, a number, a boolean, or
    (``depth`` levels) a {key:value,...} object or a [value,...] list."""
    from .oai import not_containing

    s = re.escape(Q) + not_containing(Q) + re.escape(Q)
    scalar = "(" + s + r"|-?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][-+]?[0-9]+)?|true|false|null)"  # 007 is not a number
    if depth <= 0:
        return scalar
    inner = _gemma_value(depth - 1)
    obj = r"\{(" + _GKEY + ":" + inner + "(," + _GKEY + ":" + inner + r")*)?\}"
    arr = r"\[(" + inner + "(," + inner + r")*)?\]"
    return "(" + scalar + "|" + obj + "|" + arr + ")"


_GKEY = r"[A-Za-z_][A-Za-z0-9_.\-]*"


def _gemma_to_json(text: str):
    """Gemma 4's argument syntax -> a Python value (strings first, then bare keys quoted)."""
    out, i = [], 0
    while i < len(text):
        j = text.find(Q, i)
        if j < 0:
            out.append(re.sub(r"([{,]\s*)([A-Za-z_][A-Za-z0-9_.\-]*)\s*:", r'\1"\2":', text[i:]))
            break
        out.append(re.sub(r"([{,]\s*)([A-Za-z_][A-Za-z0-9_.\-]*)\s*:", r'\1"\2":', text[i:j]))
        k = text.find(Q, j + len(Q))
        if k < 0:
            k = len(text)
        out.append(json.dumps(text[j + len(Q):k], ensure_ascii=False))
        i = k + len(Q)
    return json.loads("".join(out))


class Gemma4(ToolFormat):
    """Gemma 4: <|tool_call>call:NAME{key:value,...}<tool_call|>, strings between <|"|> tokens."""

    name = "gemma4"
    opener = "<|tool_call>"
    closer = "<tool_call|>"
    replay_raw = False  # the template writes tool results only after an assistant turn's tool_calls
    bare_start = "call:"  # the model sometimes leaves out <|tool_call> before a call
    # Gemma 4 reasons in a thought channel, <|channel>thought ... <channel|>, which it may open
    # even with thinking off: the reply may start with one, and it is reasoning, not content
    think_open, think_close = "<|channel>thought", "<channel|>"
    opens_thinking = True

    def thought_regex(self) -> str:
        """The thought block a reply may open with (the server leaves it out of a reply it has begun)."""
        from .oai import not_containing

        return "(<\\|channel>thought" + not_containing(self.think_close) + "<channel\\|>\\n*)?"

    def reply_regex(self, names, tool_choice="auto", thinking=False, preamble=True, parallel=True):
        body = super().reply_regex(names, tool_choice, False, preamble, parallel)
        if body is None:
            return None
        return self.thought_regex() + body

    def split(self, text: str) -> Tuple[str, str]:
        free, part = super().split(text)
        s = text.lstrip()
        if not part and s.startswith(self.bare_start) and self.closer in s:  # a whole reply that is a call without its opener
            return "", s
        return free, part

    def free_text(self) -> str:
        from .oai import not_containing

        # a thought block only opens the reply (see reply_regex); its markers are never content
        return not_containing(self.opener, "<|channel>", self.think_close)

    def prepare(self, msgs, tools):
        # The template writes an assistant turn as its calls, their results, then its text,
        # and closes the model's turn after that text without opening another: text written
        # before calls (a preamble, or the server's steering) ended the turn mid-task, and
        # the next reply was empty. Such text goes in the thought channel, which the
        # template writes before the calls in the current exchange (and drops for earlier
        # exchanges, as it does the model's thoughts).
        out = []
        for m in msgs:
            if m["role"] == "assistant" and m.get("tool_calls") and (m.get("content") or "").strip():
                thought = "\n\n".join(t for t in ((m.get("reasoning_content") or "").strip(), m["content"].strip()) if t)
                m = dict(m, content="", reasoning_content=thought)
            out.append(m)
        return out, (tools or None)

    def call(self, names: List[str]) -> str:
        v = _gemma_value(3)  # objects of lists of objects (Hermes Agent's clarify tool)
        return ("<\\|tool_call>call:" + _alts(names) + "\\{(" + _GKEY + ":" + v + "(," + _GKEY + ":" + v + ")*)?\\}<tool_call\\|>")

    def calls(self, call, many, at_least_one):
        return call + ("(" + call + ")*" if self.multi and many else "")

    def parse_calls(self, part: str) -> List[Tuple[str, dict]]:
        out = []
        if part.startswith(self.bare_start):
            part = self.opener + part
        for chunk in part.split(self.opener)[1:]:
            if self.closer not in chunk:  # cut before <tool_call|>: not a call
                continue
            body = chunk.split(self.closer)[0]
            if not body.startswith("call:") or "{" not in body:
                continue
            name, _, args = body[len("call:"):].partition("{")
            try:
                val = _gemma_to_json("{" + args)
            except ValueError:  # arguments that do not parse: not a call (they were sent as {})
                continue
            out.append((name.strip(), val if isinstance(val, dict) else {"value": val}))
        return out


class MistralLegacy(MistralV3):
    name = "mistral_legacy"
    legacy = True
    replay_raw = True  # prepare turns a replayed call into the template's own tool_calls turn


FORMATS = {f.name: f for f in (QwenXML(), ZayaXML(), Hermes(), Llama3JSON(), MistralV3(), MistralLegacy(), MistralV11(), Gemma4(), MiniCPMXML(),
                                LFM2Python(), FlintXML(), Inkling(), MuseGlimmer(), Fallback())}


def detect_from_template(template: Optional[str]) -> ToolFormat:
    t = template or ""
    if "<|content_invoke_tool_json|>" in t:
        return FORMATS["inkling"]
    if "<atem:function_calls>" in t and "to=self<|message|>" in t:
        return FORMATS["muse_glimmer"]
    if "<zyphra_tool_call>" in t and "<function=" in t:  # (ZAYA's: Qwen's calls in outer tags of its own)
        return FORMATS["zaya_xml"]
    if "<function=" in t and "<parameter=" in t:
        return FORMATS["qwen_xml"]
    if '<function name="' in t and '<param name="' in t:
        return FORMATS["minicpm_xml"]
    if "<|tool_call_start|>" in t:
        return FORMATS["lfm2_python"]
    if "[TOOL_CALLS]" in t:
        if "[ARGS]" in t:
            return FORMATS["mistral_v11"]
        return FORMATS["mistral_legacy"] if "tool_results" in t else FORMATS["mistral"]
    if "<|tool_call>call:" in t:
        return FORMATS["gemma4"]
    if "<arg_key>" in t and "<arg_value>" in t and ("flint_text" in t or "<|developer|>" in t):  # (Flint's, not GLM's)
        return FORMATS["flint_xml"]
    if "<tool_call>" in t:
        return FORMATS["hermes"]
    if "\"parameters\"" in t and ("ipython" in t or "<|python_tag|>" in t):
        return FORMATS["llama3_json"]
    return FORMATS["fallback"]


def chat_template(tokenizer) -> str:
    hf = getattr(tokenizer, "_tokenizer", tokenizer)
    t = getattr(hf, "chat_template", None)
    if isinstance(t, dict):  # named templates: the default one, or the tool-use one when present
        t = t.get("tool_use") or t.get("default") or next(iter(t.values()), "")
    return t or ""


_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")


def reasoning_efforts(template: str) -> Optional[List[str]]:
    """The ``reasoning_effort`` values a chat template accepts, in its own words (Qwen3.8: xhigh,
    medium, low; it raises on any other), [] if it has the switch but no list, None without one."""
    if "reasoning_effort" not in (template or ""):
        return None
    m = re.search(r"reasoning_effort\w*\s+not\s+in\s+[(\[]([^)\]]*)[)\]]", template)
    if m is None:  # (Muse Glimmer 1.5: a map from the values it takes to its own numbers, and it raises on any other)
        m = re.search(r"reasoning_effort_map\s*=\s*\{([^}]*)\}", template)
        return re.findall(r"'([^']*)'\s*:", m.group(1)) if m else []
    return [a or b for a, b in re.findall(r"'([^']*)'|\"([^\"]*)\"", m.group(1))]


def effort_for(asked: str, allowed: List[str]) -> str:
    """The value of ``allowed`` nearest to ``asked`` (OpenAI's none ... xhigh scale; a tie goes up)."""
    a = asked.strip().lower()
    if not allowed or a in allowed:
        return a if a in allowed or not allowed else allowed[0]
    known = [x for x in allowed if x in _EFFORTS]
    if a not in _EFFORTS or not known:
        return allowed[0]
    i = _EFFORTS.index(a)
    return min(known, key=lambda x: (abs(_EFFORTS.index(x) - i), -_EFFORTS.index(x)))


def detect(tokenizer) -> ToolFormat:
    return detect_from_template(chat_template(tokenizer))


def offers_thinking(tokenizer) -> bool:
    """Whether requests can turn thinking on: the generation prompt opens a think
    block (Qwen3.5), or the template has a switch and the model writes the block
    (Qwen3). Qwen3-4B-Instruct-2507's template mentions <think> but has no switch."""
    style = thinking_style(tokenizer)
    return style in ("open", "channel", "always", "effort") or (style == "model" and "enable_thinking" in chat_template(tokenizer))


def thinking_style(tokenizer) -> str:
    """'open' if the generation prompt opens a <think> block when thinking is
    on (Qwen3.5), 'model' if the model writes <think> itself (Qwen3),
    'channel' for Gemma 4 (a switch, and thoughts in <|channel>thought ...
    <channel|>), 'switch' if the template has an enable_thinking switch but
    marks thoughts some other way (the server keeps it off), 'none' if the
    template has no thinking switch, 'always' if the generation prompt opens
    a <think> block with thinking off too (LFM2.5: the model always thinks)."""
    t = chat_template(tokenizer)
    if "<|content_thinking|>" in t and "reasoning_effort" in t:
        return "effort"  # Inkling 2: no switch but an effort, 0 to 0.99, and thoughts in a message of their own
    if "to=self<|message|>" in t and "reasoning_effort_map" in t:
        return "effort"  # Muse Glimmer 1.5: no switch either, an effort from low to xhigh, thoughts in a message to itself
    if "<|channel>" in t and "enable_thinking" in t:
        return "channel"  # Gemma 4: the switch adds <|think|> to the system turn; thoughts go in a channel
    if "enable_thinking" not in t and "<think>" not in t:
        return "none"
    if "<think>" not in t:
        return "switch"
    try:
        s = tokenizer.apply_chat_template([{"role": "user", "content": "x"}], add_generation_prompt=True, enable_thinking=True,
                                          tokenize=False)
    except Exception:
        return "none"
    if not s.rstrip().endswith("<think>"):
        return "model"
    try:
        off = tokenizer.apply_chat_template([{"role": "user", "content": "x"}], add_generation_prompt=True, enable_thinking=False,
                                            tokenize=False)
    except Exception:
        return "open"
    return "always" if off.rstrip().endswith("<think>") else "open"


def thinks_when_off(tokenizer) -> bool:
    """Whether the model writes a think block with thinking off, so a reply must be kept from it: a template that
    closes the block empty with no line after it (``<think></think>``, LFM3's; Qwen3.5's is ``<think>\\n\\n</think>``).
    With thinking off LFM3-1.7B's 4-bit build opened ``<think>`` itself, or reasoned and closed ``</think>`` before
    answering (the answer then came twice), in 4 of 11 replies; its unquantized weights in 1 of 11."""
    if thinking_style(tokenizer) != "open":
        return False
    try:
        off = tokenizer.apply_chat_template([{"role": "user", "content": "x"}], add_generation_prompt=True, enable_thinking=False,
                                            tokenize=False)
    except Exception:
        return False
    return off.endswith("<think></think>")


def call_gap(tokenizer) -> str:
    """The newlines a chat template writes between two calls of one turn, for Qwen3.5's calls ("\n"; LFM3's
    "\n\n"): the grammar writes them as the template shows the model its earlier turns. "\n" when unclear."""
    calls = [{"type": "function", "function": {"name": "f", "arguments": {"a": n}}} for n in ("1", "2")]
    try:
        t = tokenizer.apply_chat_template([{"role": "user", "content": "x"}, {"role": "assistant", "content": "", "tool_calls": calls}],
                                          tokenize=False)
        i = t.index("</tool_call>") + len("</tool_call>")
        gap = t[i:t.index("<tool_call>", i)]
    except Exception:
        return "\n"
    return gap if gap and set(gap) == {"\n"} and len(gap) <= 3 else "\n"


def think_gap(tokenizer) -> str:
    """The newlines a chat template writes after ``</think>``, before the answer (Qwen3.5's two, LFM3's none): the
    grammar of a reply with thinking on closes the block as the template shows the model its earlier turns."""
    try:
        t = tokenizer.apply_chat_template([{"role": "user", "content": "x"}, {"role": "assistant", "content": "ANSWER",
                                                                               "reasoning_content": "REASON"}], tokenize=False)
        i = t.index(THINK_CLOSE, t.index("REASON")) + len(THINK_CLOSE)
        gap = t[i:t.index("ANSWER", i)]
    except Exception:
        return "\n\n"
    return gap if set(gap) <= {"\n"} and len(gap) <= 3 else "\n\n"
