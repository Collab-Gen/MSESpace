"""Shot alignment, task-specific edit routing, and preservation masks."""
from __future__ import annotations
from collections import defaultdict
import os
import re

import numpy as np

from msespace import metrics as M


RUN_EVAL_METRICS = ("psq", "ee_v3", "nep", "csep_v3", "usp", "tac")
COMPUTABLE_METRICS = ("psq", "ee_v3", "nep", "csep_v3", "usp", "tac")
VLM_METRICS = {"ee_v3", "csep_v3"}
NON_VLM_METRICS = ("psq", "nep", "usp", "tac")




def _maybe_per_shot_frames(video_path: str, shots: list[dict], stride: int, max_frames: int):
    return M.per_shot_frames(video_path, shots, stride=stride, max_frames=max_frames)


def _prepare_edited_shots(
    src_path: str,
    edited_video_path: str,
    source_shots: list[dict],
    expected_order: list[int] | None,
    stride: int,
    max_frames_per_shot: int,
    shot_backend: str,
) -> dict:
    """Detect, align, and extract edited shots once for every metric stage."""
    if shot_backend != "omnishotcut":
        frames = _maybe_per_shot_frames(
            edited_video_path, source_shots, stride, max_frames_per_shot
        )
        return {
            "detected_shots": None,
            "alignment": None,
            "matched_frames": frames,
            "psq_frames": frames,
            "shot_count_match": True,
            "expected_slots": source_shots,
        }

    from msespace.preprocess.omnishot_backend import predict_shots

    detected = predict_shots(edited_video_path)
    # The manually verified source annotations are the benchmark reference.
    # Match by order only when counts agree, as defined in the paper; T7's
    # expected_slots already carry source IDs in the requested permutation.
    source_with_ids = [dict(shot) for shot in source_shots]
    source_fps = M.video_fps(src_path)
    edited_fps = M.video_fps(edited_video_path)
    expected_slots = M.expected_shot_slots(
        source_with_ids,
        expected_order,
        frame_scale=edited_fps / max(source_fps, 1e-6),
    )
    count_match = len(detected) == len(source_shots)
    alignment = {
        "policy": "annotated-source-order",
        "pairs": [
            {"source_shot_id": int(slot["shot_id"]), "expected_index": i, "edited_index": i}
            for i, slot in enumerate(expected_slots)
        ] if count_match else [],
        "unmatched_source_shot_ids": [] if count_match else [int(s["shot_id"]) for s in source_shots],
        "unmatched_edited_indices": [] if count_match else list(range(len(detected))),
    }
    matched_frames = (
        M.matched_per_shot_frames(
            edited_video_path,
            detected,
            alignment,
            stride=stride,
            max_frames=max_frames_per_shot,
        )
        if count_match
        else {}
    )
    detected_with_ids = [
        {"shot_id": i + 1, **shot}
        for i, shot in enumerate(detected)
    ]
    psq_frames = _maybe_per_shot_frames(
        edited_video_path, detected_with_ids, stride, max_frames_per_shot
    )
    source_frames = _maybe_per_shot_frames(
        src_path, source_with_ids, stride, max_frames_per_shot
    )
    return {
        "detected_source_shots": None,
        "source_shots": source_with_ids,
        "source_frames": source_frames,
        "detected_shots": detected,
        "alignment": alignment,
        "matched_frames": matched_frames,
        "psq_frames": psq_frames,
        "shot_count_match": count_match,
        "expected_slots": expected_slots,
        "source_fps": source_fps,
        "edited_fps": edited_fps,
    }


def _t7_reordered_edit_shots(sample: dict) -> list[dict] | None:
    """Return edited-video shot slots keyed by their source shot id for T7 USP.

    T7 changes temporal order, not shot content. USP therefore compares each
    original source shot with the edited-video segment where that source shot
    should appear after applying edit.extra.new_order.
    """
    edit = sample.get("edit") or {}
    if edit.get("task_id") != "T7":
        return None
    order = (edit.get("extra") or {}).get("new_order")
    if not isinstance(order, list) or not order:
        return None

    try:
        order_ids = [int(x) for x in order]
    except (TypeError, ValueError):
        return None

    by_id = {int(sh.get("shot_id", i + 1)): sh for i, sh in enumerate(sample.get("shots") or [])}
    out: list[dict] = []
    cursor = 0
    for pos, shot_id in enumerate(order_ids, start=1):
        source_shot = by_id.get(shot_id)
        if source_shot is None:
            return None
        duration = int(source_shot["frame_end"]) - int(source_shot["frame_start"]) + 1
        if duration <= 0:
            return None
        out.append({
            "shot_id": shot_id,
            "frame_start": cursor,
            "frame_end": cursor + duration - 1,
            "source_shot_id": shot_id,
            "edited_position": pos,
        })
        cursor += duration
    return out


# SAM-3 minimum mask area (pixels). Below this, treat as a miss. For local
# NEP, miss shots are skipped instead of falling back to whole-frame scoring.
_MASK_MIN_PIXELS = 100


def _as_query_list(x) -> list[str]:
    if x is None:
        return []
    if isinstance(x, str):
        return [x] if x else []
    return [str(v) for v in x if v]


def _legacy_mask_spec(sample: dict) -> dict:
    """Best-effort mask spec for older prompt JSONs without mask_queries."""
    edit = sample["edit"]
    task_id = edit["task_id"]

    if task_id in {"T4", "T7", "T8", "T5"}:
        return {
            "nep_applicable": False,
            "edit_scope": "global_or_structural",
            "edit_type": task_id,
            "source_queries": [],
            "edited_queries": [],
            "combine": "none",
            "reason": f"task {task_id} has no local edit-region mask policy",
        }

    target_entity = edit.get("target_entity")
    if target_entity:
        for c in sample.get("characters", []):
            if c.get("id") == target_entity:
                desc = c.get("desc")
                if desc:
                    return {
                        "nep_applicable": True,
                        "edit_scope": "local",
                        "edit_type": "legacy_entity",
                        "source_queries": [desc],
                        "edited_queries": [],
                        "combine": "union",
                    }

    if task_id == "T3":
        extra = edit.get("extra") or {}
        op = extra.get("op")
        old_object = extra.get("old_object")
        new_object = extra.get("new_object")
        if op == "add":
            source_queries, edited_queries = [], [new_object] if new_object else []
        elif op == "replace":
            source_queries = [old_object] if old_object else []
            edited_queries = [new_object] if new_object else []
        elif op in {"delete", "remove"}:
            source_queries, edited_queries = [old_object] if old_object else [], []
        else:
            source_queries, edited_queries = [], []
        return {
            "nep_applicable": True,
            "edit_scope": "local",
            "edit_type": f"legacy_object_{op}" if op else "legacy_object",
            "source_queries": source_queries,
            "edited_queries": edited_queries,
            "combine": "union",
        }

    return {
        "nep_applicable": True,
        "edit_scope": "local",
        "edit_type": "legacy_target_phrase",
        "source_queries": [],
        "edited_queries": [edit.get("target_phrase")] if edit.get("target_phrase") else [],
        "combine": "union",
    }


def _get_mask_spec(sample: dict) -> dict:
    """Return structured source/edit mask queries for NEP.

    Prompt JSONs may now provide edit.mask_queries with separate queries for
    source frames and edited frames. NEP masks the union of those regions and
    normally evaluates the complement. T6 background replacement sets
    score_region="mask" so NEP evaluates the preserved foreground mask itself.
    This is essential for add/delete/replace: an anchor object is not
    necessarily the edited region.
    """
    spec = sample["edit"].get("mask_queries") or _legacy_mask_spec(sample)
    score_region = spec.get("score_region", "complement")
    if score_region == "mask":
        score_region = "inside"
    return {
        "nep_applicable": bool(spec.get("nep_applicable")),
        "edit_scope": spec.get("edit_scope"),
        "edit_type": spec.get("edit_type"),
        "source_queries": _as_query_list(spec.get("source_queries")),
        "edited_queries": _as_query_list(spec.get("edited_queries")),
        "combine": spec.get("combine", "union"),
        "score_region": score_region,
        "reason": spec.get("reason"),
    }


def _mean_or_none(values) -> float | None:
    xs = [float(v) for v in values if v is not None]
    return float(np.mean(xs)) if xs else None


def _clean_query_text(text: str | None) -> str:
    text = (text or "").strip()
    text = re.sub(r"^\s*(?:the|a|an)\s+", "", text, flags=re.IGNORECASE)
    return text.strip(" .,;:")


def _shot_instruction_map(instruction: str, *, edit_only: bool = False) -> dict[int, str]:
    out: dict[int, str] = {}
    for raw in (instruction or "").splitlines():
        m = re.match(r"\s*Shot\s+(\d+)\s*:\s*(.*)", raw, flags=re.IGNORECASE)
        if not m:
            continue
        shot_id = int(m.group(1))
        rest = m.group(2).strip()
        role_m = re.match(r"^\[(EDIT|KEEP)\]\s*(.*)", rest, flags=re.IGNORECASE)
        role = role_m.group(1).upper() if role_m else None
        if edit_only and role != "EDIT":
            continue
        text = role_m.group(2).strip() if role_m else rest
        text = re.split(
            r"\.\s*(?:Apply this edit only|Do not inherit|If the same)",
            text,
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0]
        out[shot_id] = text.strip(" .")
    return out


def _t9_shot_instruction_map(instruction: str) -> dict[int, str]:
    return _shot_instruction_map(instruction)


def _vlm_instruction_for_applicable_shots(
    sample: dict,
    default_instruction: str,
    applicable_shots: list[int],
) -> str:
    """Return only the direct edit text relevant to the VLM-scored shots.

    Prompt JSONs such as T8 contain one [EDIT] line plus several [KEEP] lines
    for human/video-generator control. VLM metrics should not see the KEEP
    lines; they judge only the edit on shots selected by applicable_shots.
    """
    edit_map = _shot_instruction_map(default_instruction, edit_only=True)
    if not edit_map:
        return default_instruction

    selected = []
    for shot_id in applicable_shots:
        text = edit_map.get(int(shot_id))
        if text:
            selected.append(text.strip(" ."))
    if not selected:
        return default_instruction
    return " ".join(f"{text}." for text in selected)


def _split_preserve_queries(instruction: str) -> list[str]:
    m = re.search(r"\bpreserving\s+(.+?)(?:\.|$)", instruction or "", flags=re.IGNORECASE)
    if not m:
        return []
    raw = m.group(1)
    parts = re.split(r",|\s+and\s+", raw, flags=re.IGNORECASE)
    return [q for q in (_clean_query_text(p) for p in parts) if q]


def _parse_t9_source_target_queries(shot_edit: dict, instruction: str) -> dict:
    """Best-effort per-shot NEP mask policy for T9 independent_per_shot rows."""
    source_task = shot_edit.get("source_task")
    edit_type = shot_edit.get("edit_type")
    target_phrase = _clean_query_text(shot_edit.get("target_phrase"))

    base = {
        "shot_id": int(shot_edit["shot_id"]),
        "edit_id": f"shot-{int(shot_edit['shot_id'])}",
        "source_task": source_task,
        "edit_type": edit_type,
        "target_phrase": target_phrase,
        "source_queries": [],
        "edited_queries": [],
        "score_region": "complement",
        "nep_applicable": False,
        "reason": None,
    }

    explicit_source_queries = _as_query_list(
        shot_edit.get("metric_source_queries", shot_edit.get("metric_source_query"))
    )
    explicit_edited_queries = _as_query_list(
        shot_edit.get("metric_edited_queries", shot_edit.get("metric_target_query"))
    )
    if (
        "metric_nep_applicable" in shot_edit
        or explicit_source_queries
        or explicit_edited_queries
    ):
        score_region = shot_edit.get("metric_score_region", "complement")
        if score_region == "mask":
            score_region = "inside"
        base.update({
            "source_queries": explicit_source_queries,
            "edited_queries": explicit_edited_queries,
            "score_region": score_region,
            "nep_applicable": bool(shot_edit.get("metric_nep_applicable")),
            "reason": shot_edit.get("metric_reason"),
        })
        return base

    if source_task == "T8":
        base["reason"] = "cinematic re-shoot changes the whole target shot"
        return base

    if source_task == "T6":
        preserve_queries = _split_preserve_queries(instruction)
        if not preserve_queries:
            base["reason"] = "background replacement has no foreground preserve queries"
            return base
        base.update({
            "source_queries": preserve_queries,
            "edited_queries": preserve_queries,
            "score_region": "inside",
            "nep_applicable": True,
        })
        return base

    source_queries: list[str] = []
    edited_queries: list[str] = []
    if source_task == "T1":
        m = re.search(
            r"\bReplace\s+(.+?)\s+with\s+(.+?)(?:,|\s+while\b|\s+keeping\b|\.|$)",
            instruction or "",
            flags=re.IGNORECASE,
        )
        if m:
            source_queries = [_clean_query_text(m.group(1))]
        edited_queries = [target_phrase] if target_phrase else []
    elif source_task == "T2":
        m = re.search(
            r"\bChange\s+(.+?)\s+to\s+(.+?)(?:\s+while\b|\s+as\b|,|\.|$)",
            instruction or "",
            flags=re.IGNORECASE,
        )
        if m:
            source_queries = [_clean_query_text(m.group(1))]
        edited_queries = [target_phrase] if target_phrase else []
    elif source_task == "T3":
        if edit_type and "delete" in edit_type:
            m = re.search(r"\bRemove\s+(.+?)\s+from\s+", instruction or "", flags=re.IGNORECASE)
            if m:
                source_queries = [_clean_query_text(m.group(1))]
        elif edit_type and "add" in edit_type:
            edited_queries = [target_phrase] if target_phrase else []
        else:
            m = re.search(
                r"\bReplace\s+(.+?)\s+with\s+(.+?)(?:,|\s+while\b|\.|$)",
                instruction or "",
                flags=re.IGNORECASE,
            )
            if m:
                source_queries = [_clean_query_text(m.group(1))]
            edited_queries = [target_phrase] if target_phrase else []

    source_queries = [q for q in source_queries if q]
    edited_queries = [q for q in edited_queries if q]
    if not source_queries and not edited_queries:
        base["reason"] = "no local mask query could be inferred"
        return base
    base.update({
        "source_queries": source_queries,
        "edited_queries": edited_queries,
        "nep_applicable": True,
    })
    return base


def _build_t9_metric_plan(sample: dict) -> dict | None:
    edit = sample.get("edit") or {}
    if edit.get("task_id") != "T9":
        return None

    extra = edit.get("extra") or {}
    mode = extra.get("mode")
    plan = {"mode": mode, "ee_units": [], "nep_targets": []}
    all_shot_ids = [int(s["shot_id"]) for s in sample.get("shots") or []]

    if mode == "independent_per_shot":
        instruction_by_shot = _t9_shot_instruction_map(edit.get("instruction") or "")
        for row in extra.get("shot_edits") or []:
            shot_id = int(row["shot_id"])
            instruction = instruction_by_shot.get(shot_id) or row.get("target_phrase") or edit.get("instruction") or ""
            source_queries = _as_query_list(
                row.get("metric_source_queries", row.get("metric_source_query"))
            )
            edited_queries = _as_query_list(
                row.get("metric_edited_queries", row.get("metric_target_query"))
            )
            unit = {
                "unit_id": f"shot-{shot_id}",
                "edit_id": f"shot-{shot_id}",
                "shot_id": shot_id,
                "source_task": row.get("source_task"),
                "edit_type": row.get("edit_type"),
                "instruction": instruction,
                "target_phrase": row.get("target_phrase") or edit.get("target_phrase") or "",
                "source_queries": source_queries,
                "edited_queries": edited_queries,
                "applicable_shots": [shot_id],
                "non_a_applicable_shots": [s for s in all_shot_ids if s != shot_id],
            }
            plan["ee_units"].append(unit)
            plan["nep_targets"].append(_parse_t9_source_target_queries(row, instruction))
        return plan

    if mode == "sequential_two_edit_prompt":
        components = {
            str(c.get("edit_id")): c
            for c in (extra.get("prompt_components") or [])
            if c.get("edit_id") is not None
        }
        object_edits = {
            str(c.get("edit_id")): c
            for c in (extra.get("object_edits") or [])
            if c.get("edit_id") is not None
        }
        targets_by_edit: dict[str, list[dict]] = defaultdict(list)
        for impact in extra.get("metric_shot_impacts") or []:
            shot_id = int(impact.get("shot_id"))
            for target in impact.get("evaluation_targets") or []:
                edit_id = str(target.get("edit_id"))
                source_query = _clean_query_text(target.get("metric_source_query") or target.get("source_phrase"))
                target_query = _clean_query_text(target.get("metric_target_query") or target.get("target_phrase"))
                nep_target = {
                    "shot_id": shot_id,
                    "edit_id": edit_id,
                    "source_task": target.get("source_task"),
                    "edit_type": target.get("edit_type"),
                    "target_object": target.get("target_object"),
                    "target_phrase": target.get("target_phrase") or target_query,
                    "source_queries": [source_query] if source_query else [],
                    "edited_queries": [target_query] if target_query else [],
                    "score_region": "complement",
                    "nep_applicable": bool(source_query or target_query),
                    "reason": None if (source_query or target_query) else "no local mask query in metric target",
                }
                plan["nep_targets"].append(nep_target)
                targets_by_edit[edit_id].append(nep_target)

        edit_ids = list(components.keys() or object_edits.keys())
        for edit_id in edit_ids:
            comp = components.get(edit_id) or {}
            obj = object_edits.get(edit_id) or {}
            shots_from_targets = sorted({int(t["shot_id"]) for t in targets_by_edit.get(edit_id, [])})
            applicable_shots = shots_from_targets or [int(s) for s in (comp.get("applicable_shots") or obj.get("applicable_shots") or [])]
            unit = {
                "unit_id": f"edit-{edit_id}",
                "edit_id": edit_id,
                "source_task": comp.get("source_task") or obj.get("source_task"),
                "edit_type": comp.get("edit_type") or obj.get("edit_type"),
                "instruction": comp.get("instruction_fragment") or edit.get("instruction") or "",
                "target_phrase": comp.get("target_phrase") or obj.get("target_phrase") or "",
                "applicable_shots": applicable_shots,
            }
            plan["ee_units"].append(unit)
        return plan

    return plan


def _mask_one_frame(mask_backend, frame: np.ndarray, query: str) -> tuple[np.ndarray | None, bool]:
    m3 = mask_backend(frame[None, ...], query)  # [1,H,W]
    m = m3[0]
    hit = bool(m.sum() >= _MASK_MIN_PIXELS)
    return (m if hit else None), hit


def _resize_mask_to(mask: np.ndarray, shape_hw: tuple[int, int]) -> np.ndarray:
    h, w = int(shape_hw[0]), int(shape_hw[1])
    if mask.shape[:2] == (h, w):
        return mask.astype(np.uint8)
    import cv2
    return cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(np.uint8)


def _build_nep_masks(
    sample: dict,
    src_frames: dict[int, np.ndarray],
    edt_frames: dict[int, np.ndarray],
    applicable: list[int],
    mask_backend,
    mask_spec: dict,
) -> tuple[dict[int, np.ndarray] | None, dict]:
    """Build union edit-region masks from source-side and edit-side queries."""
    mask_hits: dict[str, dict] = {}
    if mask_backend is None or not mask_spec.get("nep_applicable"):
        return None, mask_hits

    source_queries = mask_spec.get("source_queries") or []
    edited_queries = mask_spec.get("edited_queries") or []
    if not source_queries and not edited_queries:
        return None, mask_hits

    edit_masks: dict[int, np.ndarray] = {}
    for k, src in src_frames.items():
        if applicable and k not in applicable:
            continue
        shot_hits = {"source": {}, "edited": {}, "used": False}
        masks = []
        target_hw = src[len(src) // 2].shape[:2] if len(src) else None

        if len(src):
            frame = src[len(src) // 2]
            target_hw = frame.shape[:2]
            for query in source_queries:
                try:
                    m, hit = _mask_one_frame(mask_backend, frame, query)
                    shot_hits["source"][query] = hit
                    if m is not None:
                        masks.append(_resize_mask_to(m, target_hw))
                except Exception as e:
                    print(f"[mask] sid={sample['sample_id']} shot={k} source {query!r}: {e}")
                    shot_hits["source"][query] = False

        edt = edt_frames.get(k)
        if edt is not None and len(edt):
            frame = edt[len(edt) // 2]
            if target_hw is None:
                target_hw = frame.shape[:2]
            for query in edited_queries:
                try:
                    m, hit = _mask_one_frame(mask_backend, frame, query)
                    shot_hits["edited"][query] = hit
                    if m is not None:
                        masks.append(_resize_mask_to(m, target_hw))
                except Exception as e:
                    print(f"[mask] sid={sample['sample_id']} shot={k} edited {query!r}: {e}")
                    shot_hits["edited"][query] = False

        if masks:
            edit_masks[k] = np.maximum.reduce(masks).astype(np.uint8)
            shot_hits["used"] = True
        mask_hits[str(k)] = shot_hits

    return (edit_masks or None), mask_hits


def _build_t9_nep_masks(
    sample: dict,
    src_frames: dict[int, np.ndarray],
    edt_frames: dict[int, np.ndarray],
    targets: list[dict],
    mask_backend,
) -> tuple[dict[int, np.ndarray] | None, dict]:
    """Build per-shot union masks for T9 target rows.

    Sequential T9 can have two active edits on the same shot. NEP should mask
    the union of both edit regions before scoring the preserved complement.
    """
    mask_hits: dict[str, dict] = {}
    if mask_backend is None:
        for shot_id in sorted({int(t["shot_id"]) for t in targets}):
            mask_hits[str(shot_id)] = {"used": False, "reason": "mask backend disabled", "targets": []}
        return None, mask_hits

    masks_by_shot: dict[int, list[np.ndarray]] = defaultdict(list)
    for target in targets:
        if not target.get("nep_applicable"):
            continue
        shot_id = int(target["shot_id"])
        src = src_frames.get(shot_id)
        edt = edt_frames.get(shot_id)
        shot_hits = mask_hits.setdefault(str(shot_id), {"used": False, "targets": []})
        target_hits = {
            "edit_id": target.get("edit_id"),
            "source": {},
            "edited": {},
        }
        target_hw = None

        if src is not None and len(src):
            frame = src[len(src) // 2]
            target_hw = frame.shape[:2]
            for query in target.get("source_queries") or []:
                try:
                    m, hit = _mask_one_frame(mask_backend, frame, query)
                    target_hits["source"][query] = hit
                    if m is not None:
                        masks_by_shot[shot_id].append(_resize_mask_to(m, target_hw))
                except Exception as e:
                    print(f"[mask] sid={sample['sample_id']} shot={shot_id} source {query!r}: {e}")
                    target_hits["source"][query] = False

        if edt is not None and len(edt):
            frame = edt[len(edt) // 2]
            if target_hw is None:
                target_hw = frame.shape[:2]
            for query in target.get("edited_queries") or []:
                try:
                    m, hit = _mask_one_frame(mask_backend, frame, query)
                    target_hits["edited"][query] = hit
                    if m is not None:
                        masks_by_shot[shot_id].append(_resize_mask_to(m, target_hw))
                except Exception as e:
                    print(f"[mask] sid={sample['sample_id']} shot={shot_id} edited {query!r}: {e}")
                    target_hits["edited"][query] = False

        shot_hits["targets"].append(target_hits)

    edit_masks: dict[int, np.ndarray] = {}
    for shot_id, masks in masks_by_shot.items():
        if masks:
            edit_masks[shot_id] = np.maximum.reduce(masks).astype(np.uint8)
            mask_hits.setdefault(str(shot_id), {"targets": []})["used"] = True
    return (edit_masks or None), mask_hits


def _score_t9_nep(
    sample: dict,
    src_frames: dict[int, np.ndarray],
    edt_frames: dict[int, np.ndarray],
    t9_plan: dict,
    dino_backend,
    mask_backend,
) -> dict:
    targets = [t for t in (t9_plan.get("nep_targets") or []) if t.get("nep_applicable")]
    if not targets:
        return {
            "nep": None,
            "per_shot_nep": {},
            "n_scored": 0,
            "n_skipped": 0,
            "n_mask_missing": 0,
            "mask_mode": None,
            "reason": "T9 has no NEP-applicable local targets",
            "t9_targets": t9_plan.get("nep_targets") or [],
            "mask_hits": {},
        }

    edit_masks, mask_hits = _build_t9_nep_masks(sample, src_frames, edt_frames, targets, mask_backend)
    targets_by_shot: dict[int, list[dict]] = defaultdict(list)
    for target in targets:
        targets_by_shot[int(target["shot_id"])].append(target)

    per_shot_nep: dict[int, float] = {}
    n_skipped = 0
    n_mask_missing = 0
    mask_modes = set()
    for shot_id, shot_targets in sorted(targets_by_shot.items()):
        modes = {t.get("score_region", "complement") for t in shot_targets}
        mask_mode = "inside" if modes == {"inside"} else "complement"
        mask_modes.add(mask_mode)
        r = M.nep(
            {shot_id: src_frames[shot_id]} if shot_id in src_frames else {},
            {shot_id: edt_frames[shot_id]} if shot_id in edt_frames else {},
            per_shot_edit_masks={shot_id: edit_masks[shot_id]} if edit_masks and shot_id in edit_masks else None,
            dino_backend=dino_backend,
            require_masks=True,
            mask_mode=mask_mode,
        )
        if r.get("per_shot_nep"):
            per_shot_nep.update({int(k): float(v) for k, v in r["per_shot_nep"].items()})
        n_skipped += int(r.get("n_skipped") or 0)
        n_mask_missing += int(r.get("n_mask_missing") or 0)

    if not per_shot_nep:
        return {
            "nep": None,
            "per_shot_nep": {},
            "n_scored": 0,
            "n_skipped": n_skipped,
            "n_mask_missing": n_mask_missing,
            "mask_mode": "mixed" if len(mask_modes) > 1 else next(iter(mask_modes), None),
            "reason": "required T9 edit-region masks were missing",
            "t9_targets": t9_plan.get("nep_targets") or [],
            "mask_hits": mask_hits,
        }

    return {
        "nep": float(np.mean(list(per_shot_nep.values()))),
        "per_shot_nep": per_shot_nep,
        "n_scored": len(per_shot_nep),
        "n_skipped": n_skipped,
        "n_mask_missing": n_mask_missing,
        "mask_mode": "mixed" if len(mask_modes) > 1 else next(iter(mask_modes), None),
        "reason": None,
        "t9_targets": t9_plan.get("nep_targets") or [],
        "mask_hits": mask_hits,
    }






def _score_t9_vlm_metrics(
    src_frames: dict[int, np.ndarray],
    edt_frames: dict[int, np.ndarray],
    sample: dict,
    t9_plan: dict,
    vlm_backends,
) -> tuple[dict, dict]:
    vlm = vlm_backends[0] if vlm_backends else None
    units = t9_plan.get("ee_units") or []
    if not units:
        ee3_r = {"ee": None, "per_shot": {}, "n_applicable": 0, "reason": "T9 has no EE units"}
        csep3_r = {"csep": None, "coverage": None, "consistency": None, "n_applicable": 0}
        return ee3_r, csep3_r

    shot_scores: dict[int, list[float]] = defaultdict(list)
    unit_results = []
    for unit in units:
        ee_r = M.ee_v3(
            src_frames,
            edt_frames,
            [int(s) for s in unit.get("applicable_shots") or []],
            unit.get("instruction") or sample["edit"].get("instruction") or "",
            unit.get("target_phrase") or sample["edit"].get("target_phrase") or "",
            vlm_backend=vlm,
        )
        positive_per_shot = {
            int(k): v.get("ee")
            for k, v in (ee_r.get("per_shot") or {}).items()
            if v.get("ee") is not None
        }

        non_a_r = {
            "ee": None,
            "per_shot": {},
            "n_applicable": 0,
            "reason": "off-target preservation is excluded from EE",
        }
        non_a_per_shot = {}

        unit_scores = [
            float(v)
            for v in positive_per_shot.values()
            if v is not None
        ]
        unit_ee = float(np.mean(unit_scores)) if unit_scores else None

        for shot_id, score in positive_per_shot.items():
            shot_scores[shot_id].append(float(score))
        unit_results.append({
            **{k: unit.get(k) for k in ("unit_id", "edit_id", "shot_id", "source_task", "edit_type", "target_phrase")},
            "applicable_shots": unit.get("applicable_shots") or [],
            "non_a_applicable_shots": unit.get("non_a_applicable_shots") or [],
            "ee": unit_ee,
            "per_shot": positive_per_shot,
            "positive_ee": ee_r.get("ee"),
            "positive_per_shot": positive_per_shot,
            "non_a_ee": non_a_r.get("ee"),
            "non_a_per_shot": non_a_per_shot,
            "frame_pairs_per_shot": ee_r.get("frame_pairs_per_shot"),
            "prompt_template": ee_r.get("prompt_template"),
            "frame_scores": {
                str(k): v.get("frames") or []
                for k, v in (ee_r.get("per_shot") or {}).items()
            },
            "non_a_prompt_template": non_a_r.get("prompt_template"),
            "non_a_frame_scores": {
                str(k): v.get("frames") or []
                for k, v in (non_a_r.get("per_shot") or {}).items()
            },
            "aggregation": "positive EE over applicable shots only",
            "reason": ee_r.get("reason"),
            "non_a_reason": non_a_r.get("reason"),
        })

    ee_mean = _mean_or_none([u.get("ee") for u in unit_results])
    ee3_r = {
        "ee": ee_mean,
        "per_shot": {
            int(k): {"ee": float(np.mean(v)), "frames": []}
            for k, v in sorted(shot_scores.items())
            if v
        },
        "n_applicable": sum(len(u.get("per_shot") or {}) for u in unit_results),
        "frame_pairs_per_shot": unit_results[0].get("frame_pairs_per_shot"),
        "prompt_template": "v3-ee-edit-only-image-pair-rating:t9",
        "t9_units": unit_results,
        "aggregation": "mean over T9 edit units; each unit averages its applicable shots",
    }

    if t9_plan.get("mode") == "independent_per_shot":
        csep3_r = {
            "csep": None,
            "coverage": None,
            "consistency": None,
            "n_applicable": 0,
            "reason": "T9 independent_per_shot has unrelated one-shot edit units",
            "t9_units": [],
        }
        return ee3_r, csep3_r

    unit_by_id = {str(u.get("edit_id")): u for u in unit_results}
    csep_units = []
    for unit in units:
        edit_id = str(unit.get("edit_id"))
        applicable_shots = [int(s) for s in unit.get("applicable_shots") or []]
        if len(applicable_shots) < 2:
            csep_units.append({
                "edit_id": edit_id,
                "csep": None,
                "reason": "<2 applicable shots",
                "applicable_shots": applicable_shots,
            })
            continue
        per_shot_ee = unit_by_id.get(edit_id, {}).get("per_shot") or {}
        csep_r = M.csep_v3(
            edt_frames,
            applicable_shots,
            {int(k): float(v) for k, v in per_shot_ee.items()},
            unit.get("instruction") or sample["edit"].get("instruction") or "",
            vlm_backend=vlm,
        )
        csep_units.append({
            "edit_id": edit_id,
            "source_task": unit.get("source_task"),
            "edit_type": unit.get("edit_type"),
            "target_phrase": unit.get("target_phrase"),
            "applicable_shots": applicable_shots,
            "csep": csep_r.get("csep"),
            "coverage": csep_r.get("coverage"),
            "consistency": csep_r.get("consistency"),
            "n_pairs": csep_r.get("n_pairs"),
            "pair_scores": csep_r.get("pair_scores") or {},
            "reason": csep_r.get("reason"),
        })

    csep_vals = [u.get("csep") for u in csep_units if u.get("csep") is not None]
    csep3_r = {
        "csep": _mean_or_none(csep_vals),
        "coverage": _mean_or_none([u.get("coverage") for u in csep_units]),
        "consistency": _mean_or_none([u.get("consistency") for u in csep_units]),
        "n_applicable": sum(len(u.get("applicable_shots") or []) for u in csep_units if u.get("csep") is not None),
        "n_pairs": sum(int(u.get("n_pairs") or 0) for u in csep_units),
        "pair_scores": {
            f"{u.get('edit_id')}:{pair}": score
            for u in csep_units
            for pair, score in (u.get("pair_scores") or {}).items()
        },
        "t9_units": csep_units,
        "reason": None if csep_vals else "no T9 edit unit had >=2 applicable scored shots",
        "aggregation": "mean over per-edit CSEP values",
    }
    return ee3_r, csep3_r


