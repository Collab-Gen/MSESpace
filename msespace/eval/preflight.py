"""Check local dependencies and weights before starting a full evaluation."""
from __future__ import annotations
import importlib
import os
from pathlib import Path
import shutil


def check_environment():
    import torch
    from msespace.metrics.backends import _metric_ckpt_path

    if not torch.cuda.is_available():
        raise RuntimeError("Full evaluation requires a CUDA GPU; use --mock for a CPU pipeline check")
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is missing; install it as described in README.md")
    for name in ["transformers", "accelerate", "timm", "pyiqa", "sam3", "omnishotcut"]:
        importlib.import_module(name)
    from transformers import AutoModelForMultimodalLM, AutoProcessor  # noqa: F401
    from sam3.model_builder import build_sam3_image_model  # noqa: F401

    qwen = Path(os.environ.get("QWEN35_MODEL_PATH", str(_metric_ckpt_path("Qwen3.5-9B"))))
    for name in ["config.json", "tokenizer_config.json", "preprocessor_config.json"]:
        if not (qwen / name).is_file():
            raise FileNotFoundError(f"Incomplete Qwen3.5 checkpoint: {qwen / name}")
    if not list(qwen.glob("*.safetensors")):
        raise FileNotFoundError(f"No Qwen3.5 model weights in {qwen}")
    for variable, default in {
        "DINOV2_LOCAL_PATH": _metric_ckpt_path("dinov2", "dinov2_vits14.pth"),
        "SAM3_CKPT": _metric_ckpt_path("sam3", "sam3.pt"),
        "OMNISHOTCUT_CKPT": _metric_ckpt_path("omnishotcut", "OmniShotCut_ckpt.pth"),
    }.items():
        path = Path(os.environ.get(variable, str(default)))
        if not path.is_file():
            raise FileNotFoundError(f"Missing {variable}: {path}; run scripts/download_checkpoints.py")


if __name__ == "__main__":
    check_environment()
    print("MSESpace local dependencies and checkpoint paths are ready.")
