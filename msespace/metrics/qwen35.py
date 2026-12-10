"""Local Qwen3.5-9B visual judge. No inference service or API key is used."""
from __future__ import annotations
import hashlib
import os
from pathlib import Path
import re
import numpy as np
from .backends import VlmBackend, _metric_ckpt_path

_QWEN35_SINGLETON = None

def _parse_unit_rating(text: str, max_score: int) -> float | None:
    # 中文注释：VLM prompt 要求输出 0-5；这里从回复中取第一个数字并归一化到 [0,1]。
    if not text:
        return None
    m = re.search(r"\b([0-9](?:\.[0-9])?)\b", text)
    if not m:
        return None
    try:
        v = float(m.group(1))
    except ValueError:
        return None
    v = max(0.0, min(float(max_score), v))
    return v / max(float(max_score), 1e-6)

def _parse_yes_no(text: str) -> bool:
    # 中文注释：yes/no 裁判解析失败时走保守规则，避免长解释干扰。
    if re.search(r"^\s*(yes|true|是)\b", text or "", re.IGNORECASE):
        return True
    if re.search(r"^\s*(no|false|否|不)\b", text or "", re.IGNORECASE):
        return False
    low = (text or "").lower()
    return "yes" in low and "no" not in low.split("yes", 1)[0]

def _parse_unit_ratings(
    text: str,
    count: int,
    max_score: int,
) -> list[float | None]:
    """Parse exactly ``count`` short 0..max_score ratings."""
    if not text:
        return [None] * count
    values = []
    for token in re.findall(r"(?<![\d.])([0-9](?:\.[0-9])?)(?![\d.])", text):
        try:
            value = float(token)
        except ValueError:
            continue
        if 0.0 <= value <= float(max_score):
            values.append(value / max(float(max_score), 1e-6))
    return values if len(values) == count else [None] * count

def make_qwen35_vlm(
    model_path: str | None = None,
    model_id: str | None = None,
):
    """Local native-multimodal Qwen3.5 backend (tested target: 9B).

    One process loads one model copy. the MSESpace launcher pins each
    local shard to one visible GPU, so Qwen3.5-9B can scale to one replica per
    GPU without cross-GPU communication.
    """
    global _QWEN35_SINGLETON
    if _QWEN35_SINGLETON is not None:
        return _QWEN35_SINGLETON

    import threading
    import torch
    from PIL import Image
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    model_path = (
        model_path
        or model_id
        or os.environ.get("QWEN35_MODEL_PATH")
        or str(_metric_ckpt_path("Qwen3.5-9B"))
    )
    if not model_path:
        raise RuntimeError(
            "Set QWEN35_MODEL_PATH to the downloaded Qwen3.5 checkpoint directory"
        )
    model_dir = Path(model_path)
    if not model_dir.exists():
        raise FileNotFoundError(f"Qwen3.5 checkpoint does not exist: {model_dir}")

    image_size = int(os.environ.get("QWEN35_IMAGE_SIZE", "384"))
    frame_set_n = int(os.environ.get("QWEN35_FRAME_SET_IMAGES", "2"))
    max_new_tokens = int(os.environ.get("QWEN35_MAX_NEW_TOKENS", "32"))
    device_map = os.environ.get("QWEN35_DEVICE_MAP", "auto")
    dtype_name = os.environ.get("QWEN35_DTYPE", "bfloat16").lower()
    dtype = {
        "auto": "auto",
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }.get(dtype_name)
    if dtype is None:
        raise ValueError(f"Unsupported QWEN35_DTYPE={dtype_name!r}")

    if image_size < 32 or image_size % 32:
        raise ValueError("QWEN35_IMAGE_SIZE must be a positive multiple of 32")
    if frame_set_n < 1 or max_new_tokens < 1:
        raise ValueError("Qwen frame count and generation token limit must be positive")

    processor = AutoProcessor.from_pretrained(
        str(model_dir),
        local_files_only=True,
    )
    model = AutoModelForMultimodalLM.from_pretrained(
        str(model_dir),
        dtype=dtype,
        device_map=device_map,
        local_files_only=True,
        low_cpu_mem_usage=True,
    )
    model.eval()

    def _model_device():
        try:
            return model.device
        except Exception:
            return next(model.parameters()).device

    def _pil(frame: np.ndarray) -> Image.Image:
        arr = np.asarray(frame)
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        return Image.fromarray(arr).resize((image_size, image_size), Image.Resampling.BICUBIC)

    def _image_item(frame: np.ndarray) -> dict:
        return {
            "type": "image",
            "image": _pil(frame),
            "resized_height": image_size,
            "resized_width": image_size,
        }

    def _frame_sig(frame: np.ndarray) -> str:
        arr = np.asarray(frame)
        h = hashlib.md5()
        h.update(str(arr.shape).encode())
        h.update(arr.tobytes())
        return h.hexdigest()

    def _sample_frames(frames: np.ndarray, k: int) -> list[np.ndarray]:
        if len(frames) == 0:
            return []
        n = min(max(1, k), len(frames))
        indices = np.linspace(0, len(frames) - 1, n).round().astype(int)
        return [frames[int(i)] for i in indices]

    class _Qwen35(VlmBackend):
        is_local_model = True

        def __init__(self):
            self._lock = threading.Lock()
            self._cache = {}

        def _generate(self, content: list[dict]) -> str:
            messages = [{"role": "user", "content": content}]
            inputs = processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
                enable_thinking=False,
                images_kwargs={"size": {
                    "shortest_edge": image_size * image_size,
                    "longest_edge": image_size * image_size,
                }},
            )
            inputs = inputs.to(_model_device())
            with self._lock, torch.inference_mode():
                generated_ids = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    use_cache=True,
                )
            trimmed = [
                out_ids[len(in_ids):]
                for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            return processor.batch_decode(
                trimmed,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )[0].strip()

        def _cached_generate(self, key, content: list[dict]) -> str:
            if key not in self._cache:
                self._cache[key] = self._generate(content)
            return self._cache[key]

        def rate_image_pair(self, frame_a, frame_b, prompt, max_score=5):
            key = (
                "rate_image_pair", prompt,
                _frame_sig(frame_a), _frame_sig(frame_b), max_score,
            )
            content = [
                {"type": "text", "text": "ORIGINAL image:"},
                _image_item(frame_a),
                {"type": "text", "text": "EDITED image:"},
                _image_item(frame_b),
                {"type": "text", "text": prompt},
            ]
            return _parse_unit_rating(
                self._cached_generate(key, content),
                max_score,
            )

        def rate_image_pairs(self, pairs, prompt, max_score=5):
            if not pairs:
                return []
            key = (
                "rate_image_pairs", prompt,
                tuple((_frame_sig(a), _frame_sig(b)) for a, b in pairs),
                max_score,
            )
            batch_prompt = (
                prompt
                + f"\n\nYou will receive {len(pairs)} ORIGINAL/EDITED pairs "
                  "from the same shot at different relative times. Score each "
                  "pair independently. Output exactly one integer per pair, "
                  "in order, separated only by commas."
            )
            content = [{"type": "text", "text": batch_prompt}]
            for index, (frame_a, frame_b) in enumerate(pairs, start=1):
                content.extend([
                    {"type": "text", "text": f"[PAIR {index} ORIGINAL]"},
                    _image_item(frame_a),
                    {"type": "text", "text": f"[PAIR {index} EDITED]"},
                    _image_item(frame_b),
                ])
            ratings = _parse_unit_ratings(
                self._cached_generate(key, content),
                len(pairs),
                max_score,
            )
            if all(rating is not None for rating in ratings):
                return ratings
            # Qwen3.5 occasionally adds pair labels or an explanation despite
            # the strict output instruction.  That makes the exact-count
            # batch parser reject an otherwise usable answer.  Retry only
            # that shot as independent image-pair calls: the single-rating
            # parser is deliberately tolerant, and successful batch calls
            # still retain the one-request fast path.
            return [
                self.rate_image_pair(frame_a, frame_b, prompt, max_score)
                for frame_a, frame_b in pairs
            ]

        def rate_pair(self, frames_a, frames_b, prompt, max_score=5):
            a = _sample_frames(frames_a, frame_set_n)
            b = _sample_frames(frames_b, frame_set_n)
            if not a or not b:
                return None
            key = (
                "rate_pair", prompt,
                tuple(_frame_sig(x) for x in a),
                tuple(_frame_sig(x) for x in b),
                max_score,
            )
            content = [{"type": "text", "text": "Frame-set A:"}]
            for index, frame in enumerate(a, start=1):
                content.extend([
                    {"type": "text", "text": f"A{index}:"},
                    _image_item(frame),
                ])
            content.append({"type": "text", "text": "Frame-set B:"})
            for index, frame in enumerate(b, start=1):
                content.extend([
                    {"type": "text", "text": f"B{index}:"},
                    _image_item(frame),
                ])
            content.append({"type": "text", "text": prompt})
            return _parse_unit_rating(
                self._cached_generate(key, content),
                max_score,
            )

        def rate(self, frames, prompt, max_score=5):
            sampled = _sample_frames(frames, frame_set_n)
            if not sampled:
                return None
            key = (
                "rate", prompt,
                tuple(_frame_sig(x) for x in sampled),
                max_score,
            )
            content = []
            for index, frame in enumerate(sampled, start=1):
                content.extend([
                    {"type": "text", "text": f"Image {index}:"},
                    _image_item(frame),
                ])
            content.append({"type": "text", "text": prompt})
            return _parse_unit_rating(
                self._cached_generate(key, content),
                max_score,
            )

        def yes_no(self, frames, question):
            sampled = _sample_frames(frames, frame_set_n)
            if not sampled:
                return False
            prompt = (
                "Answer the visual question using exactly one word: yes or no. "
                f"Question: {question}"
            )
            key = (
                "yes_no", prompt,
                tuple(_frame_sig(x) for x in sampled),
            )
            content = []
            for index, frame in enumerate(sampled, start=1):
                content.extend([
                    {"type": "text", "text": f"Image {index}:"},
                    _image_item(frame),
                ])
            content.append({"type": "text", "text": prompt})
            return _parse_yes_no(self._cached_generate(key, content))

    _QWEN35_SINGLETON = _Qwen35()
    return _QWEN35_SINGLETON
