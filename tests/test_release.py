"""Regression tests for portable data, input validation, and shard aggregation."""
import hashlib
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from msespace.data import DATA_ROOT, TASKS, TASK_COUNTS, load_prompts, validate_dataset
from msespace.eval.aggregate import METRICS, aggregate_task
from msespace.eval.protocol import PROTOCOL_VERSION, metric_applicability
from msespace.eval.summarize import summarize
from msespace.eval.core import _prepare_edited_shots
from msespace.eval.run import edited_paths
from msespace.metrics.backends import get_vlm


def test_bundled_prompt_inventory():
    manifest = json.loads((DATA_ROOT / "manifest.json").read_text())
    counts = {}
    source_videos = set()
    original_ids = set()
    for task in TASKS:
        prompt_path = DATA_ROOT / "prompts" / f"{task}.json"
        records = load_prompts(prompt_path, task)
        counts[task] = len(records)
        payload = prompt_path.read_bytes()
        entry = manifest["files"][f"prompts/{task}.json"]
        assert len(payload) == entry["bytes"]
        assert hashlib.sha256(payload).hexdigest() == entry["sha256"]
        for sample in records:
            assert f"_{task}_" in sample["sample_id"]
            assert sample["original_sample_id"] not in original_ids
            original_ids.add(sample["original_sample_id"])
            source_videos.add(sample["source_video"])
            assert f"_{sample['original_task_id']}_" in sample["original_sample_id"]
            metric_applicability(sample)
    assert counts == TASK_COUNTS
    assert sum(counts.values()) == manifest["prompt_count"] == 560
    assert len(source_videos) == manifest["video_count"] == 30
    assert source_videos == {
        name.split("/", 1)[1] for name in manifest["files"] if name.startswith("videos/")
    }
    if (DATA_ROOT / "videos").is_dir():
        report = validate_dataset(DATA_ROOT)
        assert report["videos"] == 30 and report["prompts"] == 560
        assert report["tasks"] == TASK_COUNTS


def test_missing_k_outputs_are_not_silently_skipped(tmp_path):
    (tmp_path / "case_k0.mp4").touch()
    with pytest.raises(FileNotFoundError, match="case_k1.mp4"):
        edited_paths(tmp_path, "case", 2)
    assert edited_paths(tmp_path, "case", 1) == [tmp_path / "case_k0.mp4"]


def test_alignment_uses_source_annotations_and_order_not_temporal_overlap(monkeypatch):
    calls = []
    def detect(path):
        calls.append(path)
        return [{"frame_start": 0, "frame_end": 19}, {"frame_start": 20, "frame_end": 29}]
    monkeypatch.setattr("msespace.preprocess.omnishot_backend.predict_shots",
                        detect)
    monkeypatch.setattr("msespace.eval.core.M.video_fps", lambda path: 24)
    monkeypatch.setattr("msespace.eval.core.M.matched_per_shot_frames", lambda *a, **k: {})
    monkeypatch.setattr("msespace.eval.core._maybe_per_shot_frames", lambda *a, **k: {})
    annotation = [{"shot_id": 1, "frame_start": 0, "frame_end": 4},
                  {"shot_id": 2, "frame_start": 5, "frame_end": 9}]
    result = _prepare_edited_shots("source.mp4", "edited.mp4", annotation, [2, 1], 1, 2, "omnishotcut")
    assert calls == ["edited.mp4"]
    assert result["source_shots"] == annotation
    assert result["shot_count_match"]
    assert [p["source_shot_id"] for p in result["alignment"]["pairs"]] == [2, 1]


def test_aggregation_preserves_metadata_and_equal_prompt_weight(tmp_path):
    directory = tmp_path / "T1"
    directory.mkdir()
    for index, outputs in enumerate([[(0, False), (1, True)], [(0.2, True), (0.2, True)]]):
        for k, (value, match) in enumerate(outputs):
            row = {"baseline": "editor", "snapshot_id": "test", "task_id": "T1",
                   "protocol_version": PROTOCOL_VERSION, "sample_id": str(index), "k": k,
                   "shot_count_match": match, **{m: value for m in METRICS}}
            row["nep"] = None if index == 0 else value
            (directory / f"{index}_k{k}.eval.json").write_text(json.dumps(row))
    result = aggregate_task(directory, expected_k=2)
    matched = json.loads((directory / "aggregate_matched_only.json").read_text())
    assert result["baseline"] == "editor"
    assert result["scmr"] == 0.75
    assert result["ee_v3_mean"] == pytest.approx(0.35)
    assert matched["ee_v3_mean"] == pytest.approx(0.6)  # equal prompts, not 3 matched outputs
    assert result["nep_mean"] == matched["nep_mean"] == 0.2
    assert result["nep_n"] == matched["nep_n"] == 1
    assert matched["psq_mean"] == result["psq_mean"]
    assert summarize(tmp_path)["overall"]["scmr_percent"] == 75
    (directory / "0_k1.eval.json").unlink()
    with pytest.raises(ValueError, match="expected exactly K=2"):
        aggregate_task(directory, expected_k=2)


def test_all_mismatched_outputs_have_no_matched_only_score(tmp_path):
    row = {"baseline": "editor", "snapshot_id": "test", "task_id": "T1",
           "protocol_version": PROTOCOL_VERSION, "sample_id": "case", "k": 0,
           "shot_count_match": False, **{m: 0.0 for m in METRICS}}
    row["usp"] = None
    (tmp_path / "case_k0.eval.json").write_text(json.dumps(row))
    strict = aggregate_task(tmp_path)
    matched = json.loads((tmp_path / "aggregate_matched_only.json").read_text())
    assert strict["scmr"] == 0 and strict["ee_v3_mean"] == 0
    assert matched["ee_v3_mean"] is None and matched["ee_v3_n"] == 0
    assert strict["usp_mean"] is None


def test_only_local_judges_are_accepted():
    with pytest.raises(ValueError, match="choose qwen35 or mock"):
        get_vlm("remote-service")


def test_cli_end_to_end_resume_and_changed_inputs(tmp_path):
    """Use actual tiny videos to exercise both subprocess stages and resume safety."""
    import cv2

    split = tmp_path / "data"
    (split / "prompts").mkdir(parents=True)
    (split / "videos").mkdir()
    edited = tmp_path / "edited" / "T1"
    edited.mkdir(parents=True)
    frame = np.full((32, 32, 3), 80, dtype=np.uint8)
    for path in [split / "videos" / "source.mp4", edited / "case_k0.mp4"]:
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 8, (32, 32))
        assert writer.isOpened()
        for _ in range(8):
            writer.write(frame)
        writer.release()
    record = {
        "sample_id": "case", "video_id": "source", "source_video": "source.mp4",
        "characters": [], "key_objects": [],
        "shots": [{"shot_id": 1, "frame_start": 0, "frame_end": 3},
                  {"shot_id": 2, "frame_start": 4, "frame_end": 7}],
        "edit": {"task_id": "T1", "instruction": "Replace the cup.", "target_phrase": "red mug",
                 "applicable_shots": [1, 2], "mask_queries": {"nep_applicable": False}, "extra": {}},
    }
    (split / "prompts" / "T1.json").write_text(json.dumps([record]))
    out = tmp_path / "results"
    command = [sys.executable, "-m", "msespace.eval.run", "--mock", "--tasks", "T1",
               "--data-root", str(tmp_path / "data"), "--edited-dir", str(tmp_path / "edited"),
               "--output-dir", str(out), "--max-frames-per-shot", "1"]
    first = subprocess.run(command, capture_output=True, text=True)
    assert first.returncode == 0, first.stdout + first.stderr
    assert json.loads((out / "run.json").read_text())["score_type"] == "MOCK_ONLY"
    score_path = out / "T1" / "case_k0.eval.json"
    before = score_path.read_bytes()
    second = subprocess.run([*command, "--resume"], capture_output=True, text=True)
    assert second.returncode == 0, second.stdout + second.stderr
    assert score_path.read_bytes() == before
    for path in [split / "prompts" / "T1.json", edited / "case_k0.mp4"]:
        stat = path.stat()
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
        try:
            changed = subprocess.run([*command, "--resume"], capture_output=True, text=True)
            assert changed.returncode != 0
            assert "Resume configuration or input files differ" in changed.stderr
        finally:
            os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
