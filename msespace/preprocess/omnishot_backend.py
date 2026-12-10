"""Local OmniShotCut adapter; convert half-open cuts to inclusive frame ranges."""
from __future__ import annotations
from functools import lru_cache
import os
from pathlib import Path

_MODEL = None


def _ensure_loaded():
    global _MODEL
    if _MODEL is None:
        import omnishotcut
        from msespace.metrics.backends import _metric_ckpt_path
        checkpoint = Path(os.environ.get(
            "OMNISHOTCUT_CKPT",
            str(_metric_ckpt_path("omnishotcut", "OmniShotCut_ckpt.pth")),
        ))
        if not checkpoint.is_file():
            raise FileNotFoundError(
                f"OmniShotCut checkpoint missing: {checkpoint}; "
                "run scripts/download_checkpoints.py"
            )
        _MODEL = omnishotcut.load(str(checkpoint))
    return _MODEL


@lru_cache(maxsize=1024)
def _predict_cached(path: str, size: int, mtime_ns: int, clean_shot: bool, overlap: int):
    result = _ensure_loaded().inference(
        path, mode="clean_shot" if clean_shot else "default", overlap=overlap,
    )
    ranges = result if clean_shot else result[0]
    shots = tuple((int(start), int(end) - 1) for start, end in ranges if int(end) > int(start))
    if not shots:
        raise ValueError(f"No shots detected in {path}")
    return shots


def predict_shots(video_path: str, clean_shot: bool = True, overlap: int = 20) -> list[dict]:
    path = Path(video_path).resolve()
    stat = path.stat()
    shots = _predict_cached(str(path), stat.st_size, stat.st_mtime_ns, clean_shot, overlap)
    return [{"frame_start": start, "frame_end": end} for start, end in shots]
