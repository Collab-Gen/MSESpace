"""Check local Qwen loading, multimodal input settings, and batch fallback."""
from contextlib import nullcontext
import sys
import types

import numpy as np
import pytest

from msespace.metrics import qwen35


@pytest.mark.parametrize("replies,expected_calls", [
    (["5,4,3"], 1),
    (["Pair 1: 5; Pair 2: 4; Pair 3: 3", "5", "4", "3"], 4),
])
def test_local_multimodal_generation_and_fallback(monkeypatch, tmp_path, replies, expected_calls):
    replies = iter(replies)
    calls = []
    load_calls = []

    class Inputs(dict):
        def __init__(self):
            super().__init__(input_ids=np.array([[11, 12]]))
            self.input_ids = self["input_ids"]

        def to(self, device):
            assert device == "cpu"
            return self

    class Processor:
        @classmethod
        def from_pretrained(cls, path, **kwargs):
            load_calls.append((path, kwargs))
            assert kwargs["local_files_only"] is True
            return cls()

        def apply_chat_template(self, messages, **kwargs):
            assert kwargs["enable_thinking"] is False
            assert kwargs["tokenize"] is True
            assert kwargs["images_kwargs"]["size"]["longest_edge"] == 384 * 384
            images = [part["image"] for part in messages[0]["content"] if part["type"] == "image"]
            assert all(image.size == (384, 384) for image in images)
            calls.append(messages)
            return Inputs()

        def batch_decode(self, tokens, **kwargs):
            assert list(tokens[0]) == [99], "Decode only the generated suffix"
            return [next(replies)]

    class Model:
        device = "cpu"

        @classmethod
        def from_pretrained(cls, path, **kwargs):
            load_calls.append((path, kwargs))
            assert kwargs["local_files_only"] is True
            return cls()

        def eval(self):
            return self

        def generate(self, **kwargs):
            assert kwargs["do_sample"] is False
            assert kwargs["max_new_tokens"] == 32
            return np.array([[11, 12, 99]])

    torch = types.ModuleType("torch")
    torch.bfloat16, torch.float16, torch.float32 = "bf16", "fp16", "fp32"
    torch.inference_mode = nullcontext
    transformers = types.ModuleType("transformers")
    transformers.AutoProcessor = Processor
    transformers.AutoModelForMultimodalLM = Model
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setattr(qwen35, "_QWEN35_SINGLETON", None)
    monkeypatch.setenv("QWEN35_IMAGE_SIZE", "384")
    monkeypatch.setenv("QWEN35_MAX_NEW_TOKENS", "32")
    judge = qwen35.make_qwen35_vlm(model_path=str(tmp_path))
    pairs = [(np.full((16, 32, 3), index, dtype=np.uint8), np.full((16, 32, 3), index + 1, dtype=np.uint8))
             for index in range(3)]
    scores = judge.rate_image_pairs(pairs, "Replace the cup.")
    assert scores == [1, 0.8, 0.6]
    assert len(calls) == expected_calls
    assert len(load_calls) == 2
    assert judge.rate_image_pairs(pairs, "Replace the cup.") == scores
    assert len(calls) == expected_calls, "Repeated pairs should use the inference cache"
