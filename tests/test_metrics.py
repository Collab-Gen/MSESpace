"""Synthetic-data tests for the metrics layer.

These tests use mock backends — they verify the math (aggregation, edge
cases, formula structure) rather than model semantics. Run with:

    python -m pytest tests/

Each test prints a single PASS/FAIL line; non-zero exit on any failure.
"""

from __future__ import annotations
import numpy as np
import sys
import tempfile
import traceback
from pathlib import Path
from unittest.mock import patch

from msespace import metrics as M
from msespace.metrics import backends as B
from msespace.metrics.qwen35 import _parse_unit_ratings
from msespace.metrics.ee_v3 import _build_prompt as _build_ee_v3_prompt
from msespace.metrics.csep_v3 import _build_prompt as _build_csep_v3_prompt
from msespace.eval.core import (
    _build_t9_metric_plan,
    _build_t9_nep_masks,
    _score_t9_vlm_metrics,
    _t7_reordered_edit_shots,
    _vlm_instruction_for_applicable_shots,
)
from msespace.eval.judge import _score_vlm, _build_eval_json
from msespace.eval.preprocess import _preproc_one


# -- helpers -----------------------------------------------------------------

def _make_frames(seed: int, T: int = 4, H: int = 32, W: int = 32) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(T, H, W, 3), dtype=np.uint8)








class PromptScoredVlm(B.VlmBackend):
    """Return configured scores when a substring appears in the judge prompt."""
    def __init__(self, image_scores=None, pair_scores=None):
        self.image_scores = image_scores or {}
        self.pair_scores = pair_scores or {}

    def yes_no(self, frames, q): return False

    def _score(self, table, prompt):
        for key, value in table.items():
            if key in prompt:
                return float(value)
        return 0.0

    def rate_image_pair(self, frame_a, frame_b, prompt, max_score=5):
        return self._score(self.image_scores, prompt)

    def rate_pair(self, frames_a, frames_b, prompt, max_score=5):
        return self._score(self.pair_scores, prompt)


class LeakageAwareVlm(B.VlmBackend):
    """Score positive EE as perfect, but fail non-A checks on bright leaked shots."""
    def yes_no(self, frames, q): return False

    def rate_image_pair(self, frame_a, frame_b, prompt, max_score=5):
        if "shot-local edit leakage" in prompt:
            return 0.0 if float(frame_b.mean()) > 200.0 else 1.0
        return 1.0

    def rate_pair(self, frames_a, frames_b, prompt, max_score=5):
        return 1.0


def _t9_seq_sample():
    return {
        "sample_id": "toy_T9_seq",
        "video_id": "toy",
        "source_video": "toy.mp4",
        "shots": [{"shot_id": i, "frame_start": (i - 1) * 10, "frame_end": i * 10 - 1} for i in range(1, 5)],
        "edit": {
            "task_id": "T9",
            "instruction": "Change source A to target A; change source B to target B.",
            "target_phrase": "persistent two-object edits",
            "applicable_shots": [1, 2, 3, 4],
            "extra": {
                "mode": "sequential_two_edit_prompt",
                "prompt_components": [
                    {
                        "edit_id": "A",
                        "source_task": "T2",
                        "edit_type": "attribute_edit",
                        "instruction_fragment": "edit A",
                        "target_phrase": "target A",
                        "applicable_shots": [1, 2],
                    },
                    {
                        "edit_id": "B",
                        "source_task": "T2",
                        "edit_type": "attribute_edit",
                        "instruction_fragment": "edit B",
                        "target_phrase": "target B",
                        "applicable_shots": [2, 3, 4],
                    },
                ],
                "object_edits": [
                    {"edit_id": "A", "source_task": "T2", "target_phrase": "target A", "applicable_shots": [1, 2]},
                    {"edit_id": "B", "source_task": "T2", "target_phrase": "target B", "applicable_shots": [2, 3, 4]},
                ],
                "metric_shot_impacts": [
                    {
                        "shot_id": 1,
                        "evaluation_targets": [
                            {
                                "edit_id": "A",
                                "source_task": "T2",
                                "edit_type": "attribute_edit",
                                "metric_source_query": "source A",
                                "metric_target_query": "target A",
                                "target_phrase": "target A",
                            }
                        ],
                    },
                    {
                        "shot_id": 2,
                        "evaluation_targets": [
                            {
                                "edit_id": "A",
                                "source_task": "T2",
                                "edit_type": "attribute_edit",
                                "metric_source_query": "source A",
                                "metric_target_query": "target A",
                                "target_phrase": "target A",
                            },
                            {
                                "edit_id": "B",
                                "source_task": "T2",
                                "edit_type": "attribute_edit",
                                "metric_source_query": "source B",
                                "metric_target_query": "target B",
                                "target_phrase": "target B",
                            },
                        ],
                    },
                    {
                        "shot_id": 3,
                        "evaluation_targets": [
                            {
                                "edit_id": "B",
                                "source_task": "T2",
                                "edit_type": "attribute_edit",
                                "metric_source_query": "source B",
                                "metric_target_query": "target B",
                                "target_phrase": "target B",
                            }
                        ],
                    },
                    {
                        "shot_id": 4,
                        "evaluation_targets": [
                            {
                                "edit_id": "B",
                                "source_task": "T2",
                                "edit_type": "attribute_edit",
                                "metric_source_query": "source B",
                                "metric_target_query": "target B",
                                "target_phrase": "target B",
                            }
                        ],
                    },
                ],
            },
        },
    }


# -- tests -------------------------------------------------------------------











def test_ee_v3_prompt_is_edit_only_and_metadata_free():
    prompt = _build_ee_v3_prompt(
        "Replace the chef with a robot chef.",
        "Task type: T1; Edit type: role_replace; Shot id: 1",
    )
    assert "Replace the chef with a robot chef." in prompt
    banned = [
        "Task type",
        "Edit type",
        "Shot id",
        "Shot role",
        "source_task",
        "edit_type",
        "target_phrase",
        "region correctness",
        "visual quality",
        "artifact-free",
    ]
    for term in banned:
        assert term not in prompt, f"metadata or coupled criterion leaked into prompt: {term}"
    assert "Score only the requested edit" in prompt
    assert "If another edit is also visible, ignore it" in prompt
    assert "only partially visible" in prompt
    assert "visible part reflects the requested edit" in prompt
    assert "Do not require a full body" in prompt
    assert "For example" not in prompt and "robotic" not in prompt


def test_csep_v3_prompt_ignores_unrelated_edits():
    prompt = _build_csep_v3_prompt("Change the chef to a robot chef.")
    assert "Change the chef to a robot chef." in prompt
    assert "Judge only the requested edit above" in prompt
    assert "Task type" not in prompt and "Shot id" not in prompt
    assert "visible parts in both frame sets are consistent" in prompt
    assert "Do not require the same crop" in prompt
    assert "e.g." not in prompt and "hand or arm" not in prompt


def test_ee_v3_scores_only_applicable_shots():
    src = {1: _make_frames(1, T=1), 2: _make_frames(2, T=1)}
    edit = {1: _make_frames(3, T=1), 2: _make_frames(4, T=1)}
    vlm = PromptScoredVlm(image_scores={"robot hand": 1.0})
    r = M.ee_v3(
        src,
        edit,
        [2],
        "Replace the visible hand with a robot hand.",
        "",
        vlm_backend=vlm,
        frame_pairs_per_shot=1,
    )
    assert set(r["per_shot"]) == {2}, f"per_shot={r['per_shot']}"
    assert r["n_applicable"] == 1, f"n_applicable={r['n_applicable']}"
    assert r["ee"] == 1.0, f"ee={r['ee']}"


def test_t8_vlm_instruction_uses_only_edit_shot_text():
    instruction = (
        "Shot 1: [KEEP] Keep the wide cafe shot unchanged.\n"
        "Shot 2: [EDIT] Change the shooting style of shot 2 to a close-up shot, keeping the barista pouring milk.\n"
        "Shot 3: [KEEP] Keep the latte art shot unchanged."
    )
    out = _vlm_instruction_for_applicable_shots(
        {"edit": {"task_id": "T8"}},
        instruction,
        [2],
    )
    assert out == "Change the shooting style of shot 2 to a close-up shot, keeping the barista pouring milk.", out
    assert "[KEEP]" not in out and "Shot 1" not in out and "Shot 3" not in out


def test_nep_identity_is_one():
    """If edit == source, DINO sim → 1, NEP → 1."""
    src = {1: _make_frames(0), 2: _make_frames(1)}
    r = M.nep(src, src)  # edit = source
    assert r["nep"] is not None and r["nep"] > 0.999, f"nep={r['nep']}"


def test_qwen35_batch_rating_parser_is_strict():
    assert _parse_unit_ratings("5, 3, 0", 3, 5) == [1.0, 0.6, 0.0]
    assert _parse_unit_ratings("5, 3", 3, 5) == [None, None, None]
    assert _parse_unit_ratings("scores: 5, 3, 0, 1", 3, 5) == [None, None, None]


def test_nep_skips_inserted_shots():
    src = {1: _make_frames(0), 2: _make_frames(1)}
    edit = {1: _make_frames(0), 2: _make_frames(1), 3: _make_frames(2)}
    r = M.nep(src, edit, skip_shots=[3])
    assert r["nep"] is not None and r["n_scored"] == 2, f"n_scored={r['n_scored']}"


def test_nep_requires_masks_when_requested():
    src = {1: _make_frames(0), 2: _make_frames(1)}
    r = M.nep(src, src, require_masks=True)
    assert r["nep"] is None, f"nep should be None without required masks, got {r['nep']}"
    assert r["n_mask_missing"] == 2, f"n_mask_missing={r['n_mask_missing']}"

    masks = {1: np.zeros((32, 32), dtype=np.uint8), 2: np.zeros((32, 32), dtype=np.uint8)}
    r = M.nep(src, src, per_shot_edit_masks=masks, require_masks=True)
    assert r["nep"] is not None and r["n_scored"] == 2, f"n_scored={r['n_scored']}"


def test_nep_inside_mask_for_foreground_preservation():
    """T6-style NEP can score only the preserve foreground mask."""
    src = np.zeros((2, 8, 8, 3), dtype=np.uint8)
    edit = src.copy()
    src[:, :4, :4, :] = 180
    edit[:, :4, :4, :] = 180
    edit[:, 4:, 4:, :] = 240  # background changes outside the preserve mask
    mask = np.zeros((8, 8), dtype=np.uint8)
    mask[:4, :4] = 1
    r = M.nep(
        {1: src},
        {1: edit},
        per_shot_edit_masks={1: mask},
        require_masks=True,
        mask_mode="inside",
    )
    assert r["nep"] is not None and r["nep"] > 0.999, f"nep={r['nep']}"
    assert r["mask_mode"] == "inside"


def test_nep_resizes_edit_frames_and_masks():
    """Source/edit resolution mismatches should not make NEP fail."""
    src = np.zeros((2, 8, 8, 3), dtype=np.uint8)
    edit = np.zeros((2, 16, 16, 3), dtype=np.uint8)
    mask = np.zeros((16, 16), dtype=np.uint8)
    r = M.nep(
        {1: src},
        {1: edit},
        per_shot_edit_masks={1: mask},
        require_masks=True,
    )
    assert r["nep"] is not None and r["nep"] > 0.999, f"nep={r['nep']}"
    assert r["n_scored"] == 1


def test_usp_identity_is_one():
    """If an unedited shot is unchanged, USP DINO similarity is 1."""
    src = {1: _make_frames(0), 2: _make_frames(1)}
    r = M.usp(src, src, [2])
    assert r["usp"] is not None and r["usp"] > 0.999, f"usp={r['usp']}"
    assert r["n_scored"] == 1, f"n_scored={r['n_scored']}"


def test_usp_none_when_no_unedited_shots():
    r = M.usp({1: _make_frames(0)}, {1: _make_frames(0)}, [])
    assert r["usp"] is None, f"usp should be None, got {r['usp']}"
    assert r["reason"] == "no unedited shots for this prompt"


def test_unmatched_applicable_shot_makes_ee_zero():
    src = {1: _make_frames(1, T=2), 2: _make_frames(2, T=2)}
    edit = {1: _make_frames(3, T=2)}
    r = M.ee_v3(
        src, edit, [1, 2], "make the requested edit", "edited target",
        vlm_backend=PromptScoredVlm(image_scores={"requested edit": 1.0}),
    )
    assert r["per_shot"][1]["ee"] == 1.0, r
    assert r["per_shot"][2]["ee"] == 0.0, r
    assert r["n_missing"] == 1, r
    assert r["ee"] == 0.5, r


def test_unmatched_non_applicable_shot_makes_usp_zero():
    src = {1: _make_frames(1), 2: _make_frames(2)}
    edit = {1: src[1].copy()}
    r = M.usp(src, edit, [1, 2], dino_backend=B.MockDino())
    assert r["per_shot_usp"][2] == 0.0, r
    assert r["n_missing"] == 1, r
    assert abs(r["usp"] - 0.5) < 1e-6, r


def test_detected_shot_alignment_keeps_later_shots_stable():
    expected = M.expected_shot_slots([
        {"shot_id": 1, "frame_start": 0, "frame_end": 9},
        {"shot_id": 2, "frame_start": 10, "frame_end": 19},
        {"shot_id": 3, "frame_start": 20, "frame_end": 29},
    ])
    # Middle shot is absent; positional zip would incorrectly map source 2 to
    # the final edited shot. Temporal matching must leave source 2 unmatched.
    alignment = M.match_detected_shots(expected, [
        {"frame_start": 0, "frame_end": 9},
        {"frame_start": 20, "frame_end": 29},
    ])
    assert [p["source_shot_id"] for p in alignment["pairs"]] == [1, 3], alignment
    assert alignment["unmatched_source_shot_ids"] == [2], alignment


def test_ee_uses_equal_relative_positions_for_unequal_shot_lengths():
    class IndexRecordingVlm(B.VlmBackend):
        def __init__(self):
            self.pairs = []
        def yes_no(self, frames, q):
            return False
        def rate_image_pair(self, frame_a, frame_b, prompt, max_score=5):
            self.pairs.append((int(frame_a[0, 0, 0]), int(frame_b[0, 0, 0])))
            return 1.0

    src_frames = np.stack([np.full((2, 2, 3), i, np.uint8) for i in range(6)])
    edit_frames = np.stack([np.full((2, 2, 3), i, np.uint8) for i in range(4)])
    vlm = IndexRecordingVlm()
    M.ee_v3(
        {1: src_frames}, {1: edit_frames}, [1], "edit", "target",
        vlm_backend=vlm, frame_pairs_per_shot=3,
    )
    assert vlm.pairs == [(0, 0), (2, 2), (5, 3)], vlm.pairs


def test_ee_uses_one_backend_batch_call_per_shot():
    class BatchRecordingVlm(B.VlmBackend):
        def __init__(self):
            self.batch_sizes = []
        def yes_no(self, frames, q):
            return False
        def rate_image_pairs(self, pairs, prompt, max_score=5):
            self.batch_sizes.append(len(pairs))
            return [1.0] * len(pairs)

    frames = _make_frames(10, T=5)
    vlm = BatchRecordingVlm()
    r = M.ee_v3(
        {1: frames}, {1: frames}, [1], "edit", "target",
        vlm_backend=vlm, frame_pairs_per_shot=3,
    )
    assert vlm.batch_sizes == [3], vlm.batch_sizes
    assert r["ee"] == 1.0, r


def test_vlm_only_skips_judge_when_preproc_count_mismatches():
    class FailIfCalledVlm(B.VlmBackend):
        def yes_no(self, frames, q):
            raise AssertionError("VLM should not be called")

    sample = {
        "shots": [{"shot_id": 1}, {"shot_id": 2}],
        "edit": {
            "task_id": "T1",
            "instruction": "edit",
            "target_phrase": "target",
            "applicable_shots": [1, 2],
        }
    }
    scalars = {
        "applicable": [1, 2],
        "t9_plan": None,
        "mask_spec": {},
        "shot_count_match": False,
    }
    ee, csep = _score_vlm(sample, scalars, {}, {}, FailIfCalledVlm())
    assert ee["ee"] == 0.0, ee
    assert csep["csep"] == 0.0, csep


def test_shot_count_mismatch_zeros_only_applicable_metrics():
    import cv2

    def write_video(path: Path, seed: int):
        writer = cv2.VideoWriter(
            str(path), cv2.VideoWriter_fourcc(*"mp4v"), 24.0, (16, 16)
        )
        assert writer.isOpened()
        rng = np.random.default_rng(seed)
        for _ in range(8):
            writer.write(rng.integers(0, 256, (16, 16, 3), dtype=np.uint8))
        writer.release()

    sample = {
        "sample_id": "count_mismatch",
        "video_id": "toy",
        "source_video": "source.mp4",
        "shots": [
            {"shot_id": 1, "frame_start": 0, "frame_end": 3},
            {"shot_id": 2, "frame_start": 4, "frame_end": 7},
        ],
        "characters": [],
        "edit": {
            "task_id": "T1",
            "instruction": "Replace the object.",
            "target_phrase": "replacement object",
            "applicable_shots": [1, 2],
            "mask_queries": {"nep_applicable": True},
        },
    }
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        source = root / "source.mp4"
        edited = root / "edited.mp4"
        write_video(source, 1)
        write_video(edited, 2)
        with patch(
            "msespace.preprocess.omnishot_backend.predict_shots",
            return_value=[{"frame_start": 0, "frame_end": 7}],
        ):
            _, scalars = _preproc_one(
                sample, str(edited), str(root), B.get_dino("mock"), None,
                B.get_psq("mock"), "omnishotcut", 1, 2,
            )
            ee, csep = _score_vlm(sample, scalars, {}, {}, B.get_vlm("mock"))
            r = _build_eval_json(sample, scalars, ee, csep, "toy", "test", str(edited), 0)
    assert r["psq"] is not None, r
    for metric in ("ee_v3", "csep_v3", "nep", "tac"):
        assert r[metric] == 0.0, (metric, r[metric])
    assert r["usp"] is None  # all source shots are edited


def test_count_failure_keeps_single_shot_and_independent_csep_inapplicable():
    from msespace.eval.protocol import metric_applicability
    for task in ("T1", "T8", "T9"):
        sample = {"shots": [{"shot_id": 1}, {"shot_id": 2}], "edit": {
            "task_id": task, "instruction": "Edit shot 1", "target_phrase": "red cup",
            "applicable_shots": [1], "extra": {"mode": "independent_per_shot",
                "shot_edits": [{"shot_id": 1, "source_task": "T2", "target_phrase": "red cup"}]}}}
        scalars = {"applicable": [1], "mask_spec": {}, "shot_count_match": False}
        ee, csep = _score_vlm(sample, scalars, {}, {}, B.MockVlm())
        assert ee["ee"] == 0
        assert csep["csep"] is None
        assert not metric_applicability(sample)["csep_v3"]


def test_psq_clips_each_normalized_quality_component():
    frames = {1: _make_frames(0)}
    assert M.psq(frames, musiq_fn=lambda f: (150, -5))["psq"] == 0.5


def test_t7_usp_uses_reordered_corresponding_shots():
    sample = {
        "shots": [
            {"shot_id": 1, "frame_start": 0, "frame_end": 9},
            {"shot_id": 2, "frame_start": 10, "frame_end": 29},
            {"shot_id": 3, "frame_start": 30, "frame_end": 39},
        ],
        "edit": {"task_id": "T7", "extra": {"new_order": [2, 1, 3]}},
    }
    slots = _t7_reordered_edit_shots(sample)
    assert [s["shot_id"] for s in slots] == [2, 1, 3], slots
    assert [(s["frame_start"], s["frame_end"]) for s in slots] == [(0, 19), (20, 29), (30, 39)]

    src = {1: _make_frames(1), 2: _make_frames(2), 3: _make_frames(3)}
    reordered_edit = {2: src[2], 1: src[1], 3: src[3]}
    r = M.usp(src, reordered_edit, [2, 1, 3])
    assert r["usp"] is not None and r["usp"] > 0.999, f"usp={r['usp']}"
    assert r["n_scored"] == 3, f"n_scored={r['n_scored']}"


def test_tac_perfect_when_boundaries_match():
    src_shots = [
        {"shot_id": 1, "t_start": 0.0, "t_end": 2.0, "duration_sec": 2.0},
        {"shot_id": 2, "t_start": 2.0, "t_end": 5.0, "duration_sec": 3.0},
    ]
    edited_shots = [
        {"frame_start": 0, "frame_end": 47},
        {"frame_start": 48, "frame_end": 119},
    ]
    r = M.temporal_anchor_consistency(
        src_shots, edited_shots=edited_shots, source_fps=24.0, edited_fps=24.0
    )
    assert r["tac"] is not None and r["tac"] > 0.999, f"tac={r['tac']}"


def test_tac_zero_when_count_mismatch():
    src_shots = [
        {"shot_id": 1, "t_start": 0.0, "t_end": 2.0, "duration_sec": 2.0},
        {"shot_id": 2, "t_start": 2.0, "t_end": 4.0, "duration_sec": 2.0},
    ]
    r = M.temporal_anchor_consistency(
        src_shots,
        edited_shots=[{"frame_start": 0, "frame_end": 95}],
        source_fps=24.0,
        edited_fps=24.0,
    )
    assert r["tac"] == 0.0, f"tac={r['tac']}"
    assert r["shot_count_match"] is False


def test_tac_penalizes_anchor_drift():
    src_shots = [{"shot_id": 1, "t_start": 0.0, "t_end": 2.0, "duration_sec": 2.0}]
    edited_shots = [{"frame_start": 0, "frame_end": 71}]  # 0-3s at 24 fps
    r = M.temporal_anchor_consistency(
        src_shots, edited_shots=edited_shots, source_fps=24.0, edited_fps=24.0
    )
    assert r["tac"] is not None and 0.0 < r["tac"] < 1.0, f"tac={r['tac']}"
    assert r["mean_anchor_error_sec"] > 0.0


def test_tac_uses_prompt_source_shots_when_paths_are_provided():
    """Production TAC uses prompt JSON source shots as the benchmark reference."""
    prompt_src_shots = [{"shot_id": 1, "t_start": 0.0, "t_end": 99.0, "duration_sec": 99.0}]
    detected_source = [
        {"frame_start": 0, "frame_end": 47},
        {"frame_start": 48, "frame_end": 95},
    ]
    detected_edited = [
        {"frame_start": 0, "frame_end": 47},
        {"frame_start": 48, "frame_end": 95},
    ]

    def detect(path):
        return detected_source if path == "source.mp4" else detected_edited

    r = M.temporal_anchor_consistency(
        prompt_src_shots,
        "edited.mp4",
        source_video_path="source.mp4",
        source_fps=24.0,
        edited_fps=24.0,
        detect_shots_fn=detect,
    )
    assert r["tac"] == 0.0, f"tac={r['tac']}"
    assert r["expected_count"] == 1, f"expected_count={r['expected_count']}"
    assert r["edited_count"] == 2, f"edited_count={r['edited_count']}"
    assert r["source_count_from_detection"] is False


def test_tac_can_detect_source_shots_when_explicitly_requested():
    """Source-side detection remains available as an explicit diagnostic mode."""
    prompt_src_shots = [{"shot_id": 1, "t_start": 0.0, "t_end": 99.0, "duration_sec": 99.0}]
    detected_source = [
        {"frame_start": 0, "frame_end": 47},
        {"frame_start": 48, "frame_end": 95},
    ]
    detected_edited = [
        {"frame_start": 0, "frame_end": 47},
        {"frame_start": 48, "frame_end": 95},
    ]

    def detect(path):
        return detected_source if path == "source.mp4" else detected_edited

    r = M.temporal_anchor_consistency(
        prompt_src_shots,
        "edited.mp4",
        source_video_path="source.mp4",
        source_fps=24.0,
        edited_fps=24.0,
        detect_shots_fn=detect,
        detect_source_shots=True,
    )
    assert r["tac"] is not None and r["tac"] > 0.999, f"tac={r['tac']}"
    assert r["expected_count"] == 2, f"expected_count={r['expected_count']}"
    assert r["source_count_from_detection"] is True


def test_tac_t7_reorder_uses_prompt_source_anchors():
    """T7 reorder keeps prompt order, with durations from prompt source metadata."""
    prompt_src_shots = [
        {"shot_id": 1, "t_start": 0.0, "t_end": 1.0, "duration_sec": 1.0},
        {"shot_id": 2, "t_start": 1.0, "t_end": 3.0, "duration_sec": 2.0},
    ]
    detected_source = [
        {"frame_start": 0, "frame_end": 239},    # 10s
        {"frame_start": 240, "frame_end": 479},  # 10s
    ]
    detected_edited = [
        {"frame_start": 0, "frame_end": 47},   # reordered shot 2
        {"frame_start": 48, "frame_end": 71},  # reordered shot 1
    ]

    def detect(path):
        return detected_source if path == "source.mp4" else detected_edited

    r = M.temporal_anchor_consistency(
        prompt_src_shots,
        "edited.mp4",
        source_video_path="source.mp4",
        source_fps=24.0,
        edited_fps=24.0,
        expected_order=[2, 1],
        detect_shots_fn=detect,
    )
    assert r["tac"] is not None and r["tac"] > 0.999, f"tac={r['tac']}"
    assert r["source_count_from_detection"] is False
    assert r["edited_count_from_detection"] is True






def test_psq_aggregation():
    src = {1: _make_frames(0), 2: _make_frames(1)}
    r = M.psq(src)
    assert r["psq"] is not None and 0.0 <= r["psq"] <= 1.0


def test_t9_independent_per_shot_disables_csep():
    sample = {
        "sample_id": "toy_T9_ind",
        "video_id": "toy",
        "source_video": "toy.mp4",
        "shots": [{"shot_id": 1, "frame_start": 0, "frame_end": 9}, {"shot_id": 2, "frame_start": 10, "frame_end": 19}],
        "edit": {
            "task_id": "T9",
            "instruction": (
                "Shot 1: [EDIT] Change the blue bar to a bright red bar.\n"
                "Shot 2: [EDIT] Change the shooting style of shot 2 to a close-up shot."
            ),
            "target_phrase": "shot-local edits",
            "applicable_shots": [1, 2],
            "extra": {
                "mode": "independent_per_shot",
                "shot_edits": [
                    {
                        "shot_id": 1,
                        "source_task": "T2",
                        "edit_type": "attribute_edit",
                        "target_phrase": "bright red bar",
                        "metric_nep_applicable": True,
                        "metric_source_queries": ["explicit source bar"],
                        "metric_edited_queries": ["explicit edited bar"],
                        "metric_score_region": "complement",
                    },
                    {"shot_id": 2, "source_task": "T8", "edit_type": "cinematic_reshoot", "target_phrase": "close-up shot"},
                ],
            },
        },
    }
    plan = _build_t9_metric_plan(sample)
    assert [u["applicable_shots"] for u in plan["ee_units"]] == [[1], [2]]
    assert [u["non_a_applicable_shots"] for u in plan["ee_units"]] == [[2], [1]]
    assert plan["nep_targets"][0]["source_queries"] == ["explicit source bar"]
    assert plan["nep_targets"][0]["edited_queries"] == ["explicit edited bar"]
    src = {1: _make_frames(1, T=1), 2: _make_frames(2, T=1)}
    edit = {1: _make_frames(3, T=1), 2: _make_frames(4, T=1)}
    vlm = PromptScoredVlm(image_scores={"bright red bar": 0.2, "close-up shot": 0.8})
    ee_r, csep_r = _score_t9_vlm_metrics(src, edit, sample, plan, [vlm])
    assert abs(ee_r["ee"] - 0.5) < 1e-6, f"ee={ee_r['ee']}"
    assert csep_r["csep"] is None, f"independent T9 should not have CSEP, got {csep_r['csep']}"


def test_t9_independent_ee_uses_only_target_shot():
    sample = {
        "sample_id": "toy_T9_leak",
        "video_id": "toy",
        "source_video": "toy.mp4",
        "shots": [
            {"shot_id": 1, "frame_start": 0, "frame_end": 9},
            {"shot_id": 2, "frame_start": 10, "frame_end": 19},
            {"shot_id": 3, "frame_start": 20, "frame_end": 29},
        ],
        "edit": {
            "task_id": "T9",
            "instruction": "Shot 1: [EDIT] Change the blue bar to a bright red bar.",
            "target_phrase": "shot-local edit",
            "applicable_shots": [1],
            "extra": {
                "mode": "independent_per_shot",
                "shot_edits": [
                    {
                        "shot_id": 1,
                        "source_task": "T2",
                        "edit_type": "attribute_edit",
                        "target_phrase": "bright red bar",
                        "metric_source_queries": ["blue bar"],
                        "metric_edited_queries": ["bright red bar"],
                    },
                ],
            },
        },
    }
    plan = _build_t9_metric_plan(sample)
    src = {i: np.zeros((1, 8, 8, 3), dtype=np.uint8) for i in range(1, 4)}
    edit = {
        1: np.zeros((1, 8, 8, 3), dtype=np.uint8),       # target shot: positive EE is perfect
        2: np.zeros((1, 8, 8, 3), dtype=np.uint8),       # off-target: no leak
        3: np.full((1, 8, 8, 3), 255, dtype=np.uint8),   # off-target: leaked forbidden edit
    }
    ee_r, csep_r = _score_t9_vlm_metrics(src, edit, sample, plan, [LeakageAwareVlm()])
    assert ee_r["ee"] == 1.0, f"ee={ee_r['ee']}"
    unit = ee_r["t9_units"][0]
    assert unit["positive_ee"] == 1.0, unit
    assert unit["per_shot"] == {1: 1.0}, unit["per_shot"]
    assert unit["non_a_ee"] is None, unit
    assert unit["non_a_per_shot"] == {}, unit["non_a_per_shot"]
    assert unit["aggregation"] == "positive EE over applicable shots only"
    assert csep_r["csep"] is None


def test_t9_sequential_ee_and_csep_are_edit_weighted():
    sample = _t9_seq_sample()
    plan = _build_t9_metric_plan(sample)
    src = {i: _make_frames(i, T=1) for i in range(1, 5)}
    edit = {i: _make_frames(i + 10, T=1) for i in range(1, 5)}
    vlm = PromptScoredVlm(
        image_scores={"edit A": 0.4, "edit B": 1.0},
        pair_scores={"edit A": 0.25, "edit B": 1.0},
    )
    ee_r, csep_r = _score_t9_vlm_metrics(src, edit, sample, plan, [vlm])

    assert abs(ee_r["ee"] - 0.7) < 1e-6, f"EE should average edit A and B equally, got {ee_r['ee']}"
    expected_a = (0.4 * 0.25) ** 0.5
    expected = (expected_a + 1.0) / 2
    assert abs(csep_r["csep"] - expected) < 1e-6, f"csep={csep_r['csep']} expected={expected}"
    assert len(csep_r["t9_units"]) == 2, f"units={csep_r['t9_units']}"


def test_t9_nep_unions_multiple_edit_masks_per_shot():
    sample = _t9_seq_sample()
    plan = _build_t9_metric_plan(sample)
    src = {i: np.zeros((1, 20, 20, 3), dtype=np.uint8) for i in range(1, 5)}
    edit = {i: np.zeros((1, 20, 20, 3), dtype=np.uint8) for i in range(1, 5)}

    def mask_backend(frames, query):
        masks = np.zeros((len(frames), 20, 20), dtype=np.uint8)
        if query in {"source A", "target A"}:
            masks[:, :, :10] = 1
        elif query in {"source B", "target B"}:
            masks[:, :, 10:] = 1
        return masks

    masks, hits = _build_t9_nep_masks(sample, src, edit, plan["nep_targets"], mask_backend)
    assert masks is not None and 2 in masks, "shot 2 should have a union edit mask"
    assert int(masks[2].sum()) == 400, f"shot 2 union mask should cover both halves, got {masks[2].sum()}"
    assert hits["2"]["used"] is True


# -- runner ------------------------------------------------------------------

def main():
    tests = [v for k, v in globals().items() if k.startswith("test_")]
    fail = 0
    for t in tests:
        try:
            t()
            print(f"PASS  {t.__name__}")
        except Exception as e:
            fail += 1
            print(f"FAIL  {t.__name__}: {e}")
            traceback.print_exc()
    print(f"\n{len(tests) - fail}/{len(tests)} passed")
    sys.exit(0 if fail == 0 else 1)


if __name__ == "__main__":
    main()
