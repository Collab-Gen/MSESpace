"""Validate the 30 generated videos and 560 paper-numbered editing prompts."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

TASKS = {
    "T1": "Cross-shot replacement",
    "T2": "Cross-shot attribute editing",
    "T3": "Cross-shot addition and removal",
    "T4": "Global style transfer",
    "T5": "Global lighting editing",
    "T6": "Global background replacement",
    "T7": "Shot reordering",
    "T8": "Cinematic reshooting",
    "T9": "Cross-shot composite editing",
}
DATA_ROOT = Path(__file__).resolve().parents[1] / "data"
TASK_COUNTS = {task: 80 if task == "T3" else 60 for task in TASKS}


def load_prompts(path: Path, task: str | None = None) -> list[dict]:
    records = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(records, list) or not records:
        raise ValueError(f"Expected a nonempty prompt array: {path}")
    seen = set()
    for sample in records:
        sid = sample["sample_id"]
        if not isinstance(sid, str) or Path(sid).name != sid or sid in seen:
            raise ValueError(f"Invalid or duplicate sample_id in {path}: {sid}")
        seen.add(sid)
        video = sample["source_video"]
        if Path(video).name != video or not video.endswith(".mp4"):
            raise ValueError(f"source_video must be an MP4 filename: {sid}")
        edit = sample["edit"]
        if edit["task_id"] not in TASKS or (task and edit["task_id"] != task):
            raise ValueError(f"Wrong task_id for {sid}")
        if not edit.get("instruction", "").strip() or not edit.get("target_phrase", "").strip():
            raise ValueError(f"Missing instruction/target_phrase: {sid}")
        shots = sample["shots"]
        ids = [shot["shot_id"] for shot in shots]
        if len(shots) < 2 or ids != list(range(1, len(shots) + 1)):
            raise ValueError(f"Shot IDs must be consecutive, starting at 1: {sid}")
        next_start = 0
        for shot in shots:
            if shot["frame_start"] != next_start or shot["frame_end"] < next_start:
                raise ValueError(f"Non-contiguous or reversed shot range: {sid}")
            next_start = shot["frame_end"] + 1
        if not set(edit["applicable_shots"]).issubset(ids):
            raise ValueError(f"Unknown applicable_shots: {sid}")
        if not isinstance(edit.get("mask_queries"), dict):
            raise ValueError(f"Missing mask annotations: {sid}")
        if edit["task_id"] == "T7":
            if sorted(edit["extra"]["new_order"]) != ids:
                raise ValueError(f"T7 new_order must permute all shots: {sid}")
    return records


def validate_dataset(root: Path, verify_hashes: bool = True) -> dict:
    import cv2

    base = root
    videos = sorted((base / "videos").glob("*.mp4"))
    if not videos:
        raise ValueError(f"No source videos found: {base / 'videos'}")
    video_info = {}
    for path in videos:
        cap = cv2.VideoCapture(str(path))
        try:
            if not cap.isOpened():
                raise ValueError(f"Unreadable source video: {path}")
            frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = float(cap.get(cv2.CAP_PROP_FPS))
            ok, _ = cap.read()
            if frames < 1 or fps <= 0 or not ok:
                raise ValueError(f"Invalid source video: {path}")
            video_info[path.name] = frames
        finally:
            cap.release()
    counts = {}
    references = set()
    sample_ids = set()
    for task in TASKS:
        path = base / "prompts" / f"{task}.json"
        records = load_prompts(path, task)
        for sample in records:
            sid = sample["sample_id"]
            if sid in sample_ids:
                raise ValueError(f"Duplicate sample ID across tasks: {sid}")
            sample_ids.add(sid)
            name = sample["source_video"]
            references.add(name)
            if name not in video_info or sample["shots"][-1]["frame_end"] >= video_info[name]:
                raise ValueError(f"Missing video or shot range outside video: {sid}")
        counts[task] = len(records)
    if references != set(video_info):
        raise ValueError(f"Video inventory and prompt references differ: {base}")
    if len(videos) != 30 or counts != TASK_COUNTS:
        raise ValueError(f"Expected 30 videos and 560 prompts with counts {TASK_COUNTS}; got {len(videos)}, {counts}")
    if verify_hashes:
        manifest = json.loads((base / "manifest.json").read_text())
        expected = {f"videos/{name}" for name in video_info} | {f"prompts/{task}.json" for task in TASKS}
        if set(manifest["files"]) != expected:
            raise ValueError("Manifest does not cover exactly the released videos and prompts")
        for name, entry in manifest["files"].items():
            path = base / name
            if path.stat().st_size != entry["bytes"] or hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
                raise ValueError(f"Dataset checksum mismatch: {path}")
    return {"dataset": "MSESpace-generated-v1", "videos": len(video_info), "prompts": sum(counts.values()), "tasks": counts, "checksums_verified": verify_hashes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--skip-checksums", action="store_true")
    args = parser.parse_args()
    print(json.dumps(validate_dataset(args.data_root, not args.skip_checksums)))


if __name__ == "__main__":
    main()
