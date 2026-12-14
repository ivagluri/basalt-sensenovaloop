"""The MiniCPM5 dialect (openbmb's MiniCPM5 MoE): the model's Jinja chat template (ChatML turns, `<think>` reasoning, on
unless `enable_thinking` is false; earlier turns' reasoning always kept), opened with the `<s>` the tokenizer does not add,
and its own tool calls.

A reply is reasoning ending in `</think>`, the answer, then calls with nothing around them, one after another (the template
joins them with a newline): `<function name="N"><param name="K">V</param>...</function>`. A value holding `<`, `&` or a
newline is written `<![CDATA[...]]>`; strings are bare, other values JSON (resolved through the tool's schema).
"""
from __future__ import annotations

import json
import re

from serve import frontend
from serve.models.qwen import Qwen
from serve.tool_calls import Event, ToolCall, _decode_param, _text_kinds, _tool_properties, hold_back

BOS = "<s>"                     # the template's bos_token: the prompt opens with it (the tokenizer adds none)
THINK = "<think>"
THINK_END = "</think>"
FN_START = '<function name="'
FN_END = "</function>"
PARAM_START = '<param name="'
PARAM_END = "</param>"
CDATA = "<![CDATA["
CDATA_END = "]]>"
FN_HEAD = re.compile(r'^<function name="([^"<>\r\n]*)">')
PARAM_HEAD = re.compile(r'^<param name="([^"<>\r\n]*)">')


def _prefix_of(s: str, *tags: str) -> bool:
    """`s` could still grow into one of `tags`, or into a head whose name is not finished yet."""
    return any(t.startswith(s) or (s.startswith(t) and '">' not in s[len(t):] and "\n" not in s[len(t):]) for t in tags)


class MiniCPM5Parser:
    """Incremental parser of MiniCPM5 output. `state` is "reasoning", "content" or "call"; text is held back while it may
    still be the start of a tag."""

    def __init__(self, thinking: bool = True, tools: list[dict] | None = None, stream_tools: bool = True):
        self.state = "reasoning" if thinking else "content"
        self.buf = ""
        self.stream_tools = stream_tools
        self.props = {}
        for t in tools or []:
            if isinstance(t, dict):
                f = t.get("function", t)
                self.props[f.get("name")] = _tool_properties(t)
        self.sub = "fn"                 # inside a call: fn (between parameters) | value
        self.call: ToolCall | None = None
        self.args: dict = {}
        self.first = True
        self.key, self.schema, self.text_value, self.raw, self.cdata = "", None, False, "", None
        self.lead = False               # the answer after </think>: its opening newlines are the template's, dropped

    def _args(self, out: list, piece: str) -> None:
        if piece and self.stream_tools:
            out.append(Event("tool_args", piece, call=self.call))

    def _end_call(self, out: list) -> None:
        self._args(out, "}")
        out.append(Event("tool_call", call=ToolCall(name=self.call.name, arguments=self.args, id=self.call.id)))
        self.call = None

    def _emit(self, out: list, kind: str, text: str) -> None:
        if text:
            out.append(Event(kind, text))

    def _reasoning(self, out: list) -> bool:
        i = self.buf.find(THINK_END)
        if i >= 0:
            self._emit(out, "reasoning", self.buf[:i])
            self.buf, self.state, self.lead = self.buf[i + len(THINK_END):], "content", True
            return True
        keep = hold_back(self.buf, (THINK_END,))
        self._emit(out, "reasoning", self.buf[:len(self.buf) - keep])
        self.buf = self.buf[len(self.buf) - keep:]
        return False

    def _content(self, out: list) -> bool:
        if self.lead:
            if not self.buf.strip("\n"):
                return False            # only newlines so far: the answer has not begun
            self.buf, self.lead = self.buf.lstrip("\n"), False
        marks = [(i, tag) for tag in (THINK, FN_START) if (i := self.buf.find(tag)) >= 0]
        if marks:
            i, tag = min(marks, key=lambda x: x[0])
            if tag == THINK:
                self._emit(out, "content", self.buf[:i])
                self.buf, self.state = self.buf[i + len(THINK):], "reasoning"
                return True
            m = FN_HEAD.match(self.buf[i:])
            if not m:
                rest = self.buf[i:]
                if _prefix_of(rest, FN_START):   # the head's name is still coming: the newlines before it wait with it
                    j = len(self.buf[:i].rstrip("\n"))
                    self._emit(out, "content", self.buf[:j])
                    self.buf = self.buf[j:]
                    return False
                self._emit(out, "content", self.buf[:i + len(FN_START)])   # not a call: plain text
                self.buf = self.buf[i + len(FN_START):]
                return True
            self._emit(out, "content", self.buf[:i].rstrip("\n") if i else "")
            self.call = ToolCall(name=m.group(1), arguments={})
            self.args, self.first, self.sub = {}, True, "fn"
            self.buf, self.state = self.buf[i + m.end():], "call"
            if self.stream_tools:
                out.append(Event("tool_start", call=self.call))
            self._args(out, "{")
            return True
        # newlines at the end are held too: before a call they are the template's joins, dropped
        keep = hold_back(self.buf, (THINK, FN_START))
        rest = self.buf[:len(self.buf) - keep]
        keep += len(rest) - len(rest.rstrip("\n"))
        self._emit(out, "content", self.buf[:len(self.buf) - keep])
        self.buf = self.buf[len(self.buf) - keep:]
        return False

    def _call(self, out: list) -> bool:
        if self.sub == "fn":
            s = self.buf.lstrip()
            if s.startswith(FN_END):
                self._end_call(out)
                self.buf, self.state = s[len(FN_END):], "content"
                return True
            m = PARAM_HEAD.match(s)
            if m:
                self.key = m.group(1)
                self.schema = self.props.get(self.call.name, {}).get(self.key)
                text, null = _text_kinds(self.schema)
                self.text_value = text and not null
                self.raw, self.cdata = "", None
                self._args(out, ("" if self.first else ",") + json.dumps(self.key, ensure_ascii=False) + ":")
                self.first = False
                if self.text_value:
                    self._args(out, '"')
                self.buf, self.sub = s[m.end():], "value"
                return True
            if not s or _prefix_of(s, FN_END, PARAM_START):
                return False
            # unexpected text inside a call: close the streamed arguments (no tool_call) and read on as content
            self._args(out, "}")
            self.call = None
            self.buf, self.state = s, "content"
            return True

        # a value: CDATA up to its ]]> (then </param>), or bare up to </param>
        if self.cdata is None:
            if not self.buf or (CDATA.startswith(self.buf) and len(self.buf) < len(CDATA)):
                return False
            self.cdata = self.buf.startswith(CDATA)
            if self.cdata:
                self.buf = self.buf[len(CDATA):]
        close = CDATA_END + PARAM_END if self.cdata else PARAM_END
        end = self.buf.find(close)
        if end >= 0:
            chunk = self.buf[:end]
            self.raw += chunk
            value = self.raw if self.text_value else _decode_param(self.raw, self.schema)
            self.args[self.key] = value
            if self.text_value:
                self._args(out, json.dumps(chunk, ensure_ascii=False)[1:-1] + '"')
            else:
                self._args(out, json.dumps(value, ensure_ascii=False))
            self.buf, self.sub = self.buf[end + len(close):], "fn"
            return True
        keep = hold_back(self.buf, (close,))
        text, self.buf = self.buf[:len(self.buf) - keep], self.buf[len(self.buf) - keep:]
        self.raw += text
        if self.text_value:
            self._args(out, json.dumps(text, ensure_ascii=False)[1:-1])
        return False

    def feed(self, delta: str) -> list[Event]:
        self.buf += delta
        out: list[Event] = []
        while True:
            if self.state == "reasoning":
                more = self._reasoning(out)
            elif self.state == "content":
                more = self._content(out)
            else:
                more = self._call(out)
            if not more:
                return out

    def finish(self) -> list[Event]:
        out: list[Event] = []
        if self.state == "call" and self.call is not None:
            if self.sub == "value":   # a value cut off: what came, closed
                self.raw += self.buf
                value = self.raw if self.text_value else _decode_param(self.raw, self.schema)
                self.args[self.key] = value
                self._args(out, json.dumps(self.buf, ensure_ascii=False)[1:-1] + '"' if self.text_value
                           else json.dumps(value, ensure_ascii=False))
            self._args(out, "}")
            self.call = None
        elif self.buf and not (self.lead and not self.buf.strip("\n")):
            out.append(Event("reasoning" if self.state == "reasoning" else "content", self.buf))
        self.buf = ""
        return out


class MiniCPM5(Qwen):
    name = "minicpm5"
    stop_texts = ("<|im_end|>", "</s>")
    effort_turn = ""
    video_pad = ""
    video_marker = ""
    forced_call_ends_reply = False
    # chat_template.jinja: tools and several calls per turn, a leading system turn, thinking on or off; earlier turns'
    # reasoning is always kept (the template has no switch for it)
    caps = {"supports_tool_calls": True, "supports_parallel_tool_calls": True, "supports_reasoning_effort": False,
            "supports_system_role": True, "supports_preserve_reasoning": True}

    def template_kwargs(self, kwargs):
        """The template's `bos_token`, which opens the prompt; the template keeps earlier reasoning by itself."""
        out = dict(kwargs)
        out.pop("preserve_reasoning", None)
        out["bos_token"] = BOS
        return out

    def parser(self, thinking, tools, stream_tools=True):
        return MiniCPM5Parser(thinking=thinking, tools=tools, stream_tools=stream_tools)

    def forced_opening(self, name):
        return FN_START + (f'{name}">' if name else "")
