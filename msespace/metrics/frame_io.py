"""Frame extraction helpers — read per-shot frame arrays from a video file.

Used by the metrics layer when given a `consensus_shots` list to pull RGB
frames into the {shot_id: [T,H,W,3]} dicts the metrics expect.
"""

from __future__ import annotations
import numpy as np
import cv2


def video_fps(video_path: str) -> float:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    cap.release()
    return fps if fps > 0 else 24.0


def read_frames(video_path: str, frame_start: int, frame_end: int,
                stride: int = 1, max_frames: int | None = 8) -> np.ndarray:
    """Returns [T, H, W, 3] uint8 RGB. T capped at max_frames if set."""
    # 中文注释：stride 控制原始视频帧的抽样间隔；max_frames 控制每个 shot
    # 最多交给指标多少帧。先按 stride 生成候选帧，再等间隔压到 max_frames。
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open {video_path}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_start)
    target = list(range(frame_start, frame_end + 1, stride))
    if max_frames is not None and len(target) > max_frames:
        idx = np.linspace(0, len(target) - 1, max_frames).astype(int)
        target = [target[i] for i in idx]

    frames = []
    cur = frame_start
    target_set = set(target)
    while cur <= frame_end:
        ok, frame = cap.read()
        if not ok:
            break
        if cur in target_set:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            if frames and rgb.shape[:2] != frames[0].shape[:2]:
                h, w = frames[0].shape[:2]
                rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
            frames.append(rgb)
        cur += 1
    cap.release()
    if not frames:
        raise ValueError(f"No frames read from {video_path} [{frame_start}, {frame_end}]")
    return np.stack(frames)


def per_shot_frames(video_path: str, shots: list[dict],
                    stride: int = 1, max_frames: int | None = 8) -> dict[int, np.ndarray]:
    """Convenience: shots = [{shot_id, frame_start, frame_end}, ...]."""
    # 中文注释：返回结构统一为 shot_id -> RGB frame array，所有指标都吃这个格式。
    out = {}
    for s in shots:
        out[int(s["shot_id"])] = read_frames(
            video_path, int(s["frame_start"]), int(s["frame_end"]),
            stride=stride, max_frames=max_frames,
        )
    return out


def expected_shot_slots(
    source_shots: list[dict],
    expected_order: list[int] | None = None,
    frame_scale: float = 1.0,
) -> list[dict]:
    """Build expected output-timeline slots carrying stable source shot IDs.

    Normal edits keep the annotated source timeline. Structural T7 edits lay
    the source-shot durations out in ``expected_order``.
    """
    by_id = {
        int(s.get("shot_id", i + 1)): s
        for i, s in enumerate(source_shots)
    }
    if expected_order is None:
        return [
            {
                "shot_id": int(s.get("shot_id", i + 1)),
                "frame_start": int(round(int(s["frame_start"]) * frame_scale)),
                "frame_end": int(round((int(s["frame_end"]) + 1) * frame_scale)) - 1,
            }
            for i, s in enumerate(source_shots)
        ]

    slots = []
    cursor = 0
    for raw_id in expected_order:
        shot_id = int(raw_id)
        source = by_id.get(shot_id)
        if source is None:
            continue
        source_duration = int(source["frame_end"]) - int(source["frame_start"]) + 1
        duration = int(round(source_duration * frame_scale))
        if duration <= 0:
            continue
        slots.append({
            "shot_id": shot_id,
            "frame_start": cursor,
            "frame_end": cursor + duration - 1,
        })
        cursor += duration
    return slots


def _temporal_iou(a: dict, b: dict) -> float:
    start = max(int(a["frame_start"]), int(b["frame_start"]))
    end = min(int(a["frame_end"]), int(b["frame_end"]))
    intersection = max(0, end - start + 1)
    if intersection == 0:
        return 0.0
    union_start = min(int(a["frame_start"]), int(b["frame_start"]))
    union_end = max(int(a["frame_end"]), int(b["frame_end"]))
    return intersection / max(1, union_end - union_start + 1)


def match_detected_shots(
    expected_slots: list[dict],
    detected_shots: list[dict],
    min_iou: float = 0.1,
) -> dict:
    """Monotonically align detected edited shots to expected timeline slots.

    Dynamic programming maximizes total temporal IoU while permitting gaps on
    either side. A detected shot can match at most one expected source shot,
    so merged, missing, and spurious shots are represented explicitly.
    """
    n, m = len(expected_slots), len(detected_shots)
    scores = np.zeros((n + 1, m + 1), dtype=np.float64)
    choices = np.zeros((n + 1, m + 1), dtype=np.uint8)
    # choices: 1=skip expected, 2=skip detected, 3=match
    for i in range(1, n + 1):
        choices[i, 0] = 1
    for j in range(1, m + 1):
        choices[0, j] = 2

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            best = scores[i - 1, j]
            choice = 1
            if scores[i, j - 1] > best:
                best, choice = scores[i, j - 1], 2
            iou = _temporal_iou(expected_slots[i - 1], detected_shots[j - 1])
            matched = scores[i - 1, j - 1] + iou
            if iou >= min_iou and matched > best:
                best, choice = matched, 3
            scores[i, j] = best
            choices[i, j] = choice

    pairs = []
    i, j = n, m
    while i > 0 or j > 0:
        choice = choices[i, j]
        if choice == 3:
            expected = expected_slots[i - 1]
            detected = detected_shots[j - 1]
            pairs.append({
                "source_shot_id": int(expected["shot_id"]),
                "expected_index": i - 1,
                "edited_index": j - 1,
                "temporal_iou": float(_temporal_iou(expected, detected)),
                "expected_frame_start": int(expected["frame_start"]),
                "expected_frame_end": int(expected["frame_end"]),
                "edited_frame_start": int(detected["frame_start"]),
                "edited_frame_end": int(detected["frame_end"]),
            })
            i -= 1
            j -= 1
        elif choice == 1:
            i -= 1
        else:
            j -= 1
    pairs.reverse()

    matched_expected = {p["expected_index"] for p in pairs}
    matched_detected = {p["edited_index"] for p in pairs}
    return {
        "pairs": pairs,
        "unmatched_source_shot_ids": [
            int(slot["shot_id"])
            for idx, slot in enumerate(expected_slots)
            if idx not in matched_expected
        ],
        "unmatched_edited_indices": [
            idx for idx in range(m) if idx not in matched_detected
        ],
        "min_iou": float(min_iou),
    }


def matched_per_shot_frames(
    video_path: str,
    detected_shots: list[dict],
    alignment: dict,
    stride: int = 1,
    max_frames: int | None = 8,
) -> dict[int, np.ndarray]:
    """Read detected edited shots and key them by matched source shot ID."""
    out = {}
    for pair in alignment.get("pairs") or []:
        detected = detected_shots[int(pair["edited_index"])]
        out[int(pair["source_shot_id"])] = read_frames(
            video_path,
            int(detected["frame_start"]),
            int(detected["frame_end"]),
            stride=stride,
            max_frames=max_frames,
        )
    return out
