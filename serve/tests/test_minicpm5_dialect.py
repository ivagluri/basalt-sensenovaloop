"""The MiniCPM5 dialect: the architecture picks it, its prompts are transformers' apply_chat_template's on the checkpoint's
own template (fixtures/minicpm5_golden.json, made from openbmb/MiniCPM5-15B-A2.5B's tokenizer), and its parser reads the
reasoning, the answer and wrapperless <function name=...> calls with CDATA values, whole or streamed a character at a
time. Text only: no engine, no pack."""
import json
import unittest
from pathlib import Path

from serve.models import dialect_for
from serve.models.minicpm5 import MiniCPM5, MiniCPM5Parser

FIX = Path(__file__).resolve().parent / "fixtures"
TEMPLATE = (FIX / "minicpm5_chat_template.jinja").read_text(encoding="utf-8")
GOLDEN = json.loads((FIX / "minicpm5_golden.json").read_text(encoding="utf-8"))
TOOLS = [{"name": "bash", "parameters": {"type": "object", "properties": {
    "command": {"type": "string"}, "timeout": {"type": "integer"}, "env": {"type": "object"}}, "required": ["command"]}}]


def run(text, thinking=True, step=None):
    p = MiniCPM5Parser(thinking=thinking, tools=TOOLS)
    ev = []
    if step:
        for i in range(0, len(text), step):
            ev += p.feed(text[i:i + step])
    else:
        ev += p.feed(text)
    ev += p.finish()
    joined = {"reasoning": "", "content": "", "calls": [], "args": ""}
    for e in ev:
        if e.kind in ("reasoning", "content"):
            joined[e.kind] += e.text
        elif e.kind == "tool_call":
            joined["calls"].append((e.call.name, e.call.arguments))
        elif e.kind == "tool_args":
            joined["args"] += e.text
    return joined


class MiniCPM5DialectTest(unittest.TestCase):
    def test_picked_by_architecture(self):
        self.assertIsInstance(dialect_for("minicpm5_moe"), MiniCPM5)

    def test_caps(self):
        d = MiniCPM5()
        self.assertFalse(d.caps["supports_reasoning_effort"])
        self.assertEqual(d.supported_efforts(), ["none"])
        self.assertEqual(d.stop_texts, ("<|im_end|>", "</s>"))

    def test_prompts_match_transformers(self):
        d = MiniCPM5()
        tpl = d.template(TEMPLATE)
        for name, case in GOLDEN.items():
            with self.subTest(case=name):
                kw = d.template_kwargs(dict(case["kwargs"]))
                got = tpl.render(case["messages"], tools=case["tools"], add_generation_prompt=True, **kw)
                self.assertEqual(got, case["prompt"])

    def test_forced_opening(self):
        d = MiniCPM5()
        self.assertEqual(d.forced_opening("bash"), '<function name="bash">')
        self.assertEqual(d.forced_opening(None), '<function name="')

    def test_reasoning_and_answer(self):
        for step in (None, 1, 3):
            r = run("Let me think.\n</think>\n\nThe answer is 4.", step=step)
            self.assertEqual((r["reasoning"], r["content"], r["calls"]), ("Let me think.\n", "\n\nThe answer is 4.", []))
        r = run("Just text.", thinking=False)
        self.assertEqual((r["reasoning"], r["content"]), ("", "Just text."))

    def test_calls(self):
        reply = ('Plan.\n</think>\n\nRunning it.\n<function name="bash"><param name="command"><![CDATA[ls -la\n| head]]>'
                 '</param><param name="timeout">5</param><param name="env">{"A": "1"}</param></function>\n'
                 '<function name="bash"><param name="command">pwd</param></function>')
        for step in (None, 1, 2, 7):
            with self.subTest(step=step):
                r = run(reply, step=step)
                self.assertEqual(r["reasoning"], "Plan.\n")
                self.assertEqual(r["content"].strip(), "Running it.")
                self.assertEqual(r["calls"], [("bash", {"command": "ls -la\n| head", "timeout": 5, "env": {"A": "1"}}),
                                              ("bash", {"command": "pwd"})])
                self.assertEqual(json.loads("[" + r["args"].replace("}{", "},{") + "]"),
                                 [{"command": "ls -la\n| head", "timeout": 5, "env": {"A": "1"}}, {"command": "pwd"}])

    def test_text_that_is_not_a_call(self):
        r = run('Use <function name= in HTML, or a <b>tag</b>.', thinking=False, step=1)
        self.assertEqual((r["content"], r["calls"]), ('Use <function name= in HTML, or a <b>tag</b>.', []))

    def test_cut_off_call(self):
        r = run('<function name="bash"><param name="command"><![CDATA[echo hi', thinking=False)
        self.assertEqual(r["calls"], [])
        self.assertEqual(json.loads(r["args"]), {"command": "echo hi"})


if __name__ == "__main__":
    unittest.main()
