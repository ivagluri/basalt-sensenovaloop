"""The LFM3 dialect (LiquidAI LFM3): the Qwen one (the model's Jinja chat template, ChatML turns, `<tool_call><function=...>`
calls, which LFM3 writes as qwen3_coder does), with what its template does not have taken out: no reasoning-effort levels
(thinking is on or off, `enable_thinking`; earlier turns' thinking kept with `preserve_thinking`)."""
from __future__ import annotations

from serve.models.qwen import Qwen


BOS = "<|startoftext|>"   # the template's bos_token: the prompt opens with it (the tokenizer adds none)


class Lfm3(Qwen):
    name = "lfm3"
    effort_turn = ""
    # the template writes an image as <|vision_start|><|image|><|vision_end|>: its <|image|> stands for the image's rows
    image_pad = "<|image|>"
    # a video as Qwen3-VL's processor writes it (video_text): per group of two frames "<t seconds>", then the group's pads
    # between their own <|vision_start|> and <|vision_end|>; the template's marker is the whole of it
    video_pad = "<|video|>"
    video_marker = "<|vision_start|><|video|><|vision_end|>"
    # chat_template.jinja: tools and several calls per turn, a leading system turn, thinking on or off, preserve_thinking
    caps = {"supports_tool_calls": True, "supports_parallel_tool_calls": True, "supports_reasoning_effort": False,
            "supports_system_role": True, "supports_preserve_reasoning": True}

    def template_kwargs(self, kwargs):
        """The Qwen dialect's, and the template's `bos_token`, which opens the prompt."""
        out = dict(super().template_kwargs(kwargs))
        out["bos_token"] = BOS
        return out
