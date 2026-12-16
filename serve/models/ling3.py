"""The Ling-3.0 dialect: the release's Jinja chat template, <think> reasoning, and one block per call:

    <role>ASSISTANT</role>
    <think>REASONING</think>ANSWER
    <tool_call>NAME
    <arg_key>PARAM</arg_key>
    <arg_value>VALUE</arg_value>
    </tool_call><|role_end|>

The call's markers are GLM's (`<tool_call>`, `<arg_key>`, `<arg_value>`), with newlines between them that GLM's parser
already reads past, so the reply is parsed by `GlmParser`. The template opens every prompt with a SYSTEM turn that ends
in `detailed thinking on` or `off` (its `enable_thinking`), writes a turn as `<role>NAME</role>` up to `<|role_end|>`,
a tool result inside `<tool_response>` of an OBSERVATION turn, and keeps earlier turns' thinking with no switch for it.
The generation prompt ends in `\\n<think>`, or in `\\n<think></think>` when thinking is off.
"""
from __future__ import annotations

from serve import frontend
from serve.models import Dialect
from serve.models.glm5next import CALL, KEY, GlmParser


class Ling3(Dialect):
    name = "ling3"
    # generation_config.json's eos_token_id 156895 ends a turn; 156892 is the pad a tokenizer may close a text with
    stop_texts = ("<|role_end|>", "<|endoftext|>")
    reasoning_close = "</think>"                  # closes the <think> the generation prompt opened
    call_newlines = 0                             # the template writes a call straight after the thinking's close
    # chat_template.jinja: tools and several calls per turn, a leading system turn, thinking on or off with no levels;
    # earlier turns' reasoning is always kept (the template has no switch for it)
    caps = {"supports_tool_calls": True, "supports_parallel_tool_calls": True, "supports_reasoning_effort": False,
            "supports_system_role": True, "supports_preserve_reasoning": True}

    def template_kwargs(self, kwargs: dict) -> dict:
        out = dict(kwargs)
        out.pop("preserve_reasoning", None)       # the template keeps earlier reasoning by itself
        return out

    def template(self, source):
        return frontend.ChatTemplate(source)

    def parser(self, thinking, tools, stream_tools=True):
        return GlmParser(thinking=thinking, tools=tools, stream_tools=stream_tools)

    def literal_tags(self, controls):
        return frontend.literal_tags(controls)

    def forced_opening(self, name):
        # the engine replays its tool grammar over these tokens, and that grammar is the adapter's ToolForm: the
        # opening, the name, then a newline and the first <arg_key>
        return CALL + (f"{name}\n{KEY}" if name else "")
