"""Edit effectiveness: normalized local-judge ratings on aligned image pairs.

Three frame pairs per applicable shot are averaged by default.
Set EE_V3_FRAME_PAIRS to change this sampling configuration."""
from __future__ import annotations
import os
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from . import backends as B


# Single-shot rating prompt. VLM-visible inputs are only:
# ORIGINAL image, EDITED image, and the requested edit text.
# Internal benchmark metadata stays outside the prompt for attribution/routing.
_EE_PROMPT_TEMPLATE = """You are a strict visual judge of edit effectiveness.

You are shown two corresponding images:
- ORIGINAL: the source image before editing.
- EDITED: the generated image after editing.

Your only job is to decide whether the requested edit is visible and correctly applied in EDITED compared with ORIGINAL.

Requested edit:
"{edit_request}"

Evaluation scope:
- This image pair is already selected from a shot where the requested edit should be evaluated.
- Judge only the visible evidence in this image pair for the requested edit.
- If the edited subject or object is only partially visible, evaluate whether the visible part reflects the requested edit.
- Do not require a full body, full object, or canonical view when the shot framing or occlusion only shows part of the edited target.
- If no relevant part of the edited target is visible in either image, treat the result as unverifiable and give a low ambiguity score instead of guessing.

Judging rules:
- Score only the requested edit above.
- Do not judge background preservation, identity preservation, temporal consistency, or overall image quality.
- Ignore unrelated changes unless they make it impossible to verify whether the requested edit happened.
- If another edit is also visible, ignore it and judge only the requested edit above.
- For global edits such as style, lighting, background, or camera/framing changes, judge only that requested visual axis.

Score 0-5:
0 = relevant visual evidence is visible but the requested edit is absent, opposite, or applied to the wrong target.
1 = the requested edit is barely visible, highly ambiguous, or the relevant visual evidence is not visible enough to verify.
2 = the requested edit is partially attempted but mostly incorrect or too weak.
3 = the requested edit is clearly present but incomplete, weak, or only partly correct.
4 = the requested edit is mostly correct and easy to verify, with minor misses.
5 = the requested edit is fully and unambiguously achieved.

Output ONLY one integer from 0 to 5. No explanation."""


def _build_prompt(instruction: str, target_phrase: str) -> str:
    # 中文注释：VLM 只看直接可理解的编辑要求，不看 task_id/shot_id/edit_type
    # 等 benchmark metadata。target_phrase 仅作为旧数据缺少 instruction 时的后备。
    # 模板要求 VLM 只输出 0-5 的整数，后端再归一化到 [0,1]。
    edit_request = (instruction or "").strip() or (target_phrase or "").strip()
    return _EE_PROMPT_TEMPLATE.format(
        edit_request=edit_request or "the requested edit",
    )


def ee_v3(
    per_shot_source_frames: dict[int, np.ndarray],
    per_shot_edit_frames:   dict[int, np.ndarray],
    applicable_shots: list[int],
    instruction: str,
    target_phrase: str,
    vlm_backend=None,
    vlm_max_workers: int | None = None,
    frame_pairs_per_shot: int | None = None,
) -> dict:
    """Matched-frame VLM rating; mean over frames, then over applicable shots."""
    # 中文注释：EE_v3 是当前 headline 的编辑有效性指标。
    # 它不依赖 CLIP-T 的文本图像相似度增量，而是让 VLM 直接比较
    # source frames 和 edited frames，判断指令是否被成功执行。
    if vlm_backend is None:
        vlm_backend = B.get_vlm("mock")
    if vlm_max_workers is None:
        vlm_max_workers = int(os.environ.get("VLM_MAX_WORKERS", 8))
    if frame_pairs_per_shot is None:
        frame_pairs_per_shot = int(os.environ.get("EE_V3_FRAME_PAIRS", 3))
    if getattr(vlm_backend, "is_local_model", False):
        # Local VLM generation is GPU-bound and model objects are generally not
        # thread-safe; keep calls serial even if VLM_MAX_WORKERS is high.
        vlm_max_workers = 1

    prompt = _build_prompt(instruction, target_phrase)

    # 中文注释：只对 source/edit 均有帧的 applicable shot 调 VLM。
    # 探测/匹配后缺失的 applicable shot 必须保留在分母中并记 0，
    # 否则漏生成镜头反而会抬高 EE。
    valid_shots = [
        k for k in applicable_shots
        if k in per_shot_source_frames and k in per_shot_edit_frames
        and len(per_shot_source_frames[k]) and len(per_shot_edit_frames[k])
    ]
    missing_shots = [int(k) for k in applicable_shots if k not in valid_shots]
    if not applicable_shots:
        return {"ee": None, "per_shot": {}, "n_applicable": 0,
                "n_missing": 0, "reason": "no applicable shots"}

    def _pair_indices(n_src: int, n_edit: int) -> list[tuple[int, int]]:
        # Source/edit shot durations may differ. Sample each side independently
        # at the same normalized positions rather than reusing raw indices.
        if n_src <= 0 or n_edit <= 0:
            return []
        m = min(max(1, frame_pairs_per_shot), n_src, n_edit)
        if m == 1:
            return [((n_src - 1) // 2, (n_edit - 1) // 2)]
        src_idx = np.linspace(0, n_src - 1, m).round().astype(int)
        edit_idx = np.linspace(0, n_edit - 1, m).round().astype(int)
        return [(int(si), int(ei)) for si, ei in zip(src_idx, edit_idx)]

    def _score_shot(k):
        # 中文注释：每个 shot 内按相同相对时间点抽取 source/edit 帧对，
        # 逐对让 VLM 评分，再对这些帧对取平均，得到该 shot 的 EE。
        sf = per_shot_source_frames[k]
        ef = per_shot_edit_frames[k]
        frame_rows = []
        indices = _pair_indices(len(sf), len(ef))
        ratings = vlm_backend.rate_image_pairs(
            [(sf[si], ef[ei]) for si, ei in indices],
            prompt,
            max_score=5,
        )
        if len(ratings) != len(indices) or any(r is None for r in ratings):
            raise RuntimeError(
                f"VLM returned {len(ratings)} ratings for {len(indices)} pairs "
                "or an unparseable rating"
            )
        for (si, ei), r in zip(indices, ratings):
            frame_rows.append({
                # 中文注释：source_idx/edit_idx 是该 shot 内被抽中的帧序号；
                # ee 是归一化后的帧对分数，raw 保留后端原始解析结果。
                "source_idx": si,
                "edit_idx": ei,
                "ee": r if r is not None else 0.0,
                "raw": r,
            })
        if not frame_rows:
            return k, None, [], "no matched frames"
        shot_score = float(np.mean([x["ee"] for x in frame_rows]))
        return k, shot_score, frame_rows, None

    per_shot = {
        k: {
            "ee": 0.0, "raw": None, "frames": [],
            "error": "unmatched or unreadable edited shot",
        }
        for k in missing_shots
    }
    if valid_shots:
        with ThreadPoolExecutor(max_workers=min(vlm_max_workers, len(valid_shots))) as ex:
            for k, r, frame_rows, err in ex.map(_score_shot, valid_shots):
                # Backend errors propagate out of ex.map so the shard fails
                # visibly and can be retried; inference failures must never become
                # benchmark score zero.
                per_shot[k] = {
                    "ee": r if r is not None else 0.0,
                    "raw": r,
                    "frames": frame_rows,
                    "error": err,
                }

    scores = [v["ee"] for v in per_shot.values()]
    ee_mean = float(np.mean(scores)) if scores else None
    return {
        # 中文注释：最终 EE_v3 是所有 applicable shot 的 VLM 分数平均值。
        "ee": ee_mean,
        "per_shot": per_shot,
        "n_applicable": len(per_shot),
        "n_missing": len(missing_shots),
        "frame_pairs_per_shot": frame_pairs_per_shot,
        "prompt_template": "v3-ee-edit-only-image-pair-rating",
    }
