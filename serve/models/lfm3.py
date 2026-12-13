"""The LFM3 dialect (LiquidAI LFM3): the Qwen one (the model's Jinja chat template, ChatML turns, `<tool_call><function=...>`
calls, which LFM3 writes as qwen3_coder does), with what its template does not have taken out: no reasoning-effort levels
(thinking is on or off, `enable_thinking`; earlier turns' thinking kept with `preserve_thinking`)."""
from __future__ import annotations

from serve.models.qwen import Qwen


class Lfm3(Qwen):
    name = "lfm3"
    effort_turn = ""
    # chat_template.jinja: tools and several calls per turn, a leading system turn, thinking on or off, preserve_thinking
    caps = {"supports_tool_calls": True, "supports_parallel_tool_calls": True, "supports_reasoning_effort": False,
            "supports_system_role": True, "supports_preserve_reasoning": True}
