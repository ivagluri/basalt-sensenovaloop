"""Nanbeige's ChatML template uses Qwen XML tool calls and an on/off thinking switch."""
from serve.models.qwen import Qwen


class Nanbeige(Qwen):
    name = "nanbeige"
    effort_turn = ""
    caps = dict(Qwen.caps, supports_reasoning_effort=False, supports_preserve_reasoning=False)

    def template_kwargs(self, kwargs: dict) -> dict:
        return {k: v for k, v in kwargs.items() if k != "preserve_reasoning"}
