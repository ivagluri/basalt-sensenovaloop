"""The Ling-3.0 dialect: the architecture picks it, the server's renderer writes the prompts the release's own tokenizer
writes (fixtures/ling3_golden.json, made from inclusionAI/Ling-3.0-tiny's apply_chat_template), and GLM's parser reads
the calls Ling writes with newlines between their markers. Text only: no engine, no pack."""
import itertools
import json
import unittest
from pathlib import Path

from serve.models import dialect_for
from serve.models.glm5next import GlmParser
from serve.models.ling3 import Ling3

FIX = Path(__file__).parent / "fixtures"
TEMPLATE = (FIX / "ling3_chat_template.jinja").read_text(encoding="utf-8")
GOLDEN = json.loads((FIX / "ling3_golden.json").read_text(encoding="utf-8"))
# Ling-3.2-air's template and prompts its own tokenizer writes (apply_chat_template, preserve_thinking on and off,
# picture and video parts)
AIR_TEMPLATE = (FIX / "ling3air_chat_template.jinja").read_text(encoding="utf-8")
AIR_GOLDEN = json.loads((FIX / "ling3air_golden.json").read_text(encoding="utf-8"))
# as a dialect's parser takes them: the function, not its wrapper
TOOLS = [{"name": "get_weather", "description": "Weather for a city.",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
                         "required": ["city"]}}]
# a reply as the template's own tool instruction spells a call
REPLY = ("Two cities.</think>Checking.\n<tool_call>get_weather\n<arg_key>city</arg_key>\n<arg_value>Paris</arg_value>\n"
         "<arg_key>days</arg_key>\n<arg_value>2</arg_value>\n</tool_call>\n<tool_call>get_weather\n<arg_key>city</arg_key>\n"
         "<arg_value>Rome</arg_value>\n</tool_call>")


def parse(text, thinking=True, cuts=()):
    """(reasoning, answer, calls) from feeding `text` to the dialect's parser in pieces cut at `cuts`."""
    parser = Ling3().parser(thinking, TOOLS)
    events, last = [], 0
    for at in sorted(set(c for c in cuts if 0 < c < len(text))):
        events += parser.feed(text[last:at])
        last = at
    events += parser.feed(text[last:]) + parser.finish()
    return ("".join(e.text for e in events if e.kind == "reasoning"), "".join(e.text for e in events if e.kind == "content"),
            [(e.call.name, e.call.arguments) for e in events if e.kind == "tool_call"])


class Ling3DialectTest(unittest.TestCase):
    def test_picked_by_architecture(self):
        self.assertIsInstance(dialect_for("ling3"), Ling3)

    def test_the_stops_and_caps_are_the_releases(self):
        d = Ling3()
        self.assertEqual(d.stop_texts, ("<|role_end|>", "<|endoftext|>"))
        self.assertEqual(d.reasoning_close, "</think>")
        self.assertTrue(d.caps["supports_tool_calls"] and d.caps["supports_parallel_tool_calls"] and d.caps["supports_system_role"])
        self.assertFalse(d.caps["supports_reasoning_effort"])
        self.assertEqual(d.supported_efforts(), ["none"])          # thinking on or off, no levels

    def test_prompts_are_the_tokenizers_own(self):
        d = Ling3()
        for name, case in GOLDEN.items():
            with self.subTest(name):
                text = d.template(TEMPLATE).render(case["messages"], tools=case["tools"], add_generation_prompt=True,
                                                   **d.template_kwargs(case["kwargs"]))
                self.assertEqual(text, case["prompt"])

    def test_airs_prompts_are_its_tokenizers_own(self):
        d = Ling3()
        for name, case in AIR_GOLDEN.items():
            with self.subTest(name):
                kw = dict(case["kwargs"])
                if "preserve_thinking" in kw:   # as a request asks for it
                    kw["preserve_reasoning"] = kw.pop("preserve_thinking")
                text = d.template(AIR_TEMPLATE).render(case["messages"], tools=case["tools"], add_generation_prompt=True,
                                                       **d.template_kwargs(kw))
                self.assertEqual(text, case["prompt"])

    def test_a_newline_follows_each_picture_as_airs_processor_writes(self):
        from serve.service_prompt import ServicePrompt
        d = Ling3()
        marker = d.image_marker
        user = "see " + marker + " here"          # a marker typed in a message stays text
        prompt = "<role>HUMAN</role>" + marker + user + marker + "x"
        a = len("<role>HUMAN</role>" + marker)
        out, plain, cuts = ServicePrompt._splice(prompt, [(a, a + len(user))], [a + len(user)], marker, marker + d.image_suffix)
        self.assertEqual(out, "<role>HUMAN</role>" + marker + "\n" + user + marker + "\nx")
        self.assertEqual(plain, [(a + 1, a + 1 + len(user))])
        self.assertEqual(cuts, [a + 1 + len(user)])

    def test_video_text_is_airs_processor_text(self):
        # processing_bailingmm2.py with use_interleaved_frame_timestamp: per group "<t seconds>" and its pads between the
        # image markers, the groups between the video markers
        self.assertEqual(Ling3().video_text([0.0, 1.5], 2),
                         "<|video_start|><0.0 seconds><|vision_start|><|video_pad|><|video_pad|><|vision_end|>"
                         "<1.5 seconds><|vision_start|><|video_pad|><|video_pad|><|vision_end|><|video_end|>")

    def test_preserve_reasoning_is_airs_preserve_thinking(self):
        self.assertEqual(Ling3().template_kwargs({"enable_thinking": False, "preserve_reasoning": False}),
                         {"enable_thinking": False, "preserve_thinking": False})   # Air's switch; Tiny's template ignores it
        self.assertEqual(Ling3().template_kwargs({"enable_thinking": True}), {"enable_thinking": True})

    def test_the_generation_prompt_opens_or_closes_the_thinking(self):
        d = Ling3()
        on = d.template(TEMPLATE).render([{"role": "user", "content": "Hi"}], add_generation_prompt=True)
        off = d.template(TEMPLATE).render([{"role": "user", "content": "Hi"}], add_generation_prompt=True, enable_thinking=False)
        self.assertTrue(on.endswith("<role>ASSISTANT</role>\n<think>"))
        self.assertTrue(off.endswith("<role>ASSISTANT</role>\n<think></think>"))
        self.assertIn("detailed thinking off<|role_end|>", off)

    def test_reasoning_answer_and_two_calls_with_typed_arguments(self):
        reasoning, answer, calls = parse(REPLY)
        self.assertEqual((reasoning, answer), ("Two cities.", "Checking."))
        self.assertEqual(calls, [("get_weather", {"city": "Paris", "days": 2}), ("get_weather", {"city": "Rome"})])

    def test_every_split_of_the_reply_parses_the_same_way(self):
        whole = parse(REPLY)
        for at in range(1, len(REPLY)):
            self.assertEqual(parse(REPLY, cuts=(at,)), whole, at)
        for a, b in itertools.combinations(range(1, len(REPLY), 7), 2):
            self.assertEqual(parse(REPLY, cuts=(a, b)), whole, (a, b))

    def test_thinking_off_starts_in_the_answer(self):
        self.assertEqual(parse("4", thinking=False), ("", "4", []))
        self.assertEqual(parse("<tool_call>get_weather\n<arg_key>city</arg_key>\n<arg_value>Paris</arg_value>\n</tool_call>",
                               thinking=False), ("", "", [("get_weather", {"city": "Paris"})]))

    def test_the_forced_opening_is_the_tool_grammars_and_reads_back_as_a_call(self):
        d = Ling3()
        self.assertEqual(d.forced_opening("get_weather"), "<tool_call>get_weather\n<arg_key>")
        self.assertEqual(d.forced_opening(None), "<tool_call>")
        self.assertIsInstance(d.parser(False, TOOLS), GlmParser)
        text = d.forced_opening("get_weather") + "city</arg_key>\n<arg_value>Oslo</arg_value>\n</tool_call>"
        self.assertEqual(parse(text, thinking=False), ("", "", [("get_weather", {"city": "Oslo"})]))


if __name__ == "__main__":
    unittest.main()
