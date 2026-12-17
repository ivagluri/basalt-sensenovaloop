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
a tool result inside `<tool_response>` of an OBSERVATION turn, and keeps earlier turns' thinking (Ling-3.2-air's template:
unless `preserve_thinking` is false). Ling-3.2-air's template also takes image and video parts.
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
    # Ling-3.2-air's pictures: its processor writes a newline after each (processing_bailingmm2.py _expand_image_tokens)
    image_marker = "<|vision_start|><|image_pad|><|vision_end|>"
    image_suffix = "\n"
    # Ling-3.2-air's video: the template's marker, replaced as its processor does with use_interleaved_frame_timestamp
    video_pad = "<|video_pad|>"
    video_marker = "<|video_start|><|video_pad|><|video_end|>"
    # its processor's frames: 4,718,592 pixels x 2 over the sampled frames (bailingmm_utils_video.py), the engine's
    # max_tokens x 2048
    video_max_tokens = 4608
    # chat_template.jinja: tools and several calls per turn, a leading system turn, thinking on or off with no levels;
    # earlier turns' reasoning is always kept (the template has no switch for it)
    caps = {"supports_tool_calls": True, "supports_parallel_tool_calls": True, "supports_reasoning_effort": False,
            "supports_system_role": True, "supports_preserve_reasoning": True}

    def template_kwargs(self, kwargs: dict) -> dict:
        out = dict(kwargs)
        # Ling-3.0-tiny's template keeps earlier reasoning by itself; Ling-3.2-air's has `preserve_thinking` (default
        # true), which a request's preserve_reasoning sets (Tiny's template ignores the name)
        keep = out.pop("preserve_reasoning", None)
        if keep is not None:
            out["preserve_thinking"] = bool(keep)
        return out

    def template(self, source):
        return frontend.ChatTemplate(source)

    def parser(self, thinking, tools, stream_tools=True):
        return GlmParser(thinking=thinking, tools=tools, stream_tools=stream_tools)

    def literal_tags(self, controls):
        return frontend.literal_tags(controls)

    def video_text(self, times, rows):
        # per two-frame group its time and its pads between the image markers (processing_bailingmm2.py), the whole
        # between the video markers, no newline after them
        groups = "".join(f"<{t:.1f} seconds><|vision_start|>{self.video_pad * rows}<|vision_end|>" for t in times)
        return "<|video_start|>" + groups + "<|video_end|>"

    def forced_opening(self, name):
        # the engine replays its tool grammar over these tokens, and that grammar is the adapter's ToolForm: the
        # opening, the name, then a newline and the first <arg_key>
        return CALL + (f"{name}\n{KEY}" if name else "")
