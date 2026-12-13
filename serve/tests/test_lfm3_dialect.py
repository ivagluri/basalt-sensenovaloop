"""The LFM3 dialect: the architecture picks it, its template opens the prompt with the BOS token the tokenizer does not add,
an image's `<|image|>` (and a video's `<|video|>`) stands for its rows, and the effort levels LFM3's template lacks are not
advertised. Text only: no engine, no pack."""
import unittest

from serve.models import dialect_for
from serve.models.lfm3 import Lfm3
from serve.models.qwen import Qwen

# the opening and the media parts of the checkpoint's template (LiquidAI/LFM3-VL-2B, chat_template.jinja), trimmed to what
# these checks read
TEMPLATE = """{{- bos_token -}}{%- for message in messages %}{{- '<|im_start|>' + message.role + '\\n' }}
{%- for item in message.content %}{%- if item.type == 'image' %}{{- '<|vision_start|><|image|><|vision_end|>' }}
{%- elif item.type == 'video' %}{{- '<|vision_start|><|video|><|vision_end|>' }}{%- else %}{{- item.text }}{%- endif %}{%- endfor %}
{{- '<|im_end|>\\n' }}{%- endfor %}{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}{%- endif %}"""


class Lfm3DialectTest(unittest.TestCase):
    def test_picked_by_architecture(self):
        d = dialect_for("lfm3")
        self.assertIsInstance(d, Lfm3)
        self.assertIsInstance(d, Qwen)

    def test_caps(self):
        d = Lfm3()
        self.assertFalse(d.caps["supports_reasoning_effort"])
        self.assertTrue(d.caps["supports_preserve_reasoning"])
        self.assertEqual(d.effort_turn, "")

    def test_media_tokens(self):
        d = Lfm3()
        self.assertEqual((d.image_pad, d.image_start), ("<|image|>", "<|vision_start|>"))
        self.assertEqual(d.video_pad, "<|video|>")
        self.assertEqual(d.video_marker, "<|vision_start|><|video|><|vision_end|>")
        self.assertEqual(d.video_text([0.25, 1.25], 2),
                         "<0.2 seconds><|vision_start|><|video|><|video|><|vision_end|>"
                         "<1.2 seconds><|vision_start|><|video|><|video|><|vision_end|>")

    def test_bos_opens_the_prompt(self):
        d = Lfm3()
        kw = d.template_kwargs({"enable_thinking": False, "preserve_reasoning": True})
        self.assertEqual(kw, {"enable_thinking": False, "preserve_thinking": True, "bos_token": "<|startoftext|>"})
        text = d.template(TEMPLATE).render(
            [{"role": "user", "content": [{"type": "text", "text": "Describe."}, {"type": "image"}]}],
            add_generation_prompt=True, **kw)
        self.assertEqual(text, "<|startoftext|><|im_start|>user\nDescribe.<|vision_start|><|image|><|vision_end|><|im_end|>\n"
                               "<|im_start|>assistant\n")


if __name__ == "__main__":
    unittest.main()
