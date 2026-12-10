"""Cache shot alignment, frames, masks, and non-VLM metrics."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path

import numpy as np
from tqdm import tqdm

from msespace import metrics as M
from msespace.metrics import backends as B
from msespace.eval.core import (
    _maybe_per_shot_frames, _build_nep_masks, _get_mask_spec,
    _prepare_edited_shots, _build_t9_metric_plan,
    _score_t9_nep, _build_t9_nep_masks,
)

from .protocol import PREPROC_SCHEMA_VERSION, metric_applicability


def _pack_frame_dict(prefix: str, per_shot: dict[int, np.ndarray]) -> dict:
    """Serialize a {shot_id: frames [T,H,W,3]} dict for np.savez."""
    out = {}
    shot_ids = sorted(per_shot.keys())
    out[f"{prefix}_shot_ids"] = np.asarray(shot_ids, dtype=np.int32)
    for k in shot_ids:
        out[f"{prefix}_{k}"] = per_shot[k].astype(np.uint8)
    return out


def _pack_mask_dict(prefix: str, masks: dict[int, np.ndarray] | None) -> dict:
    if not masks:
        return {f"{prefix}_shot_ids": np.asarray([], dtype=np.int32)}
    out = {f"{prefix}_shot_ids": np.asarray(sorted(masks.keys()), dtype=np.int32)}
    for k, m in masks.items():
        out[f"{prefix}_{k}"] = m.astype(np.uint8)
    return out


def _preproc_one(
    sample: dict,
    edited_video_path: str,
    videos_root: str,
    dino_backend,
    mask_backend,
    psq_fn,
    shot_backend: str,
    stride: int,
    max_frames_per_shot: int,
) -> tuple[dict, dict]:
    """Return (npz_dict, scalars_dict). npz_dict goes to .npz, scalars to json."""
    src_path = os.path.join(videos_root, sample["source_video"])
    shots = sample["shots"]
    edit = sample["edit"]
    task_id = edit["task_id"]
    applicable = edit.get("applicable_shots", [s["shot_id"] for s in shots])
    unedited = [s["shot_id"] for s in shots if s["shot_id"] not in applicable]
    t9_plan = _build_t9_metric_plan(sample) if task_id == "T9" else None
    if task_id == "T7":
        order = (edit.get("extra") or {}).get("new_order")
        expected_order = [int(x) for x in order] if isinstance(order, list) else None
    else:
        expected_order = None

    prepared = _prepare_edited_shots(
        src_path, edited_video_path, shots, expected_order,
        stride, max_frames_per_shot, shot_backend,
    )
    src_frames = prepared.get("source_frames") or _maybe_per_shot_frames(
        src_path, shots, stride, max_frames_per_shot
    )
    edt_frames = prepared["matched_frames"]
    psq_frames = prepared["psq_frames"]
    shot_count_match = prepared["shot_count_match"]

    mask_spec = _get_mask_spec(sample)

    # NEP masks
    if not shot_count_match:
        edit_masks, mask_hits = None, {}
    elif t9_plan is not None:
        targets = [t for t in (t9_plan.get("nep_targets") or []) if t.get("nep_applicable")]
        if targets:
            edit_masks, mask_hits = _build_t9_nep_masks(
                sample, src_frames, edt_frames, targets, mask_backend
            )
        else:
            edit_masks, mask_hits = None, {}
    else:
        edit_masks, mask_hits = _build_nep_masks(
            sample, src_frames, edt_frames, applicable, mask_backend, mask_spec
        )

    # PSQ
    psq_r = M.psq(psq_frames, musiq_fn=psq_fn) if psq_fn is not None else \
        {"psq": None, "per_shot_psq": {}}

    # NEP
    if not shot_count_match:
        nep_r = {
            "nep": 0.0, "per_shot_nep": {}, "n_scored": 0,
            "n_skipped": len(shots), "n_mask_missing": 0,
            "reason": "edited shot count differs from expected count",
        }
    elif t9_plan is not None:
        nep_r = _score_t9_nep(
            sample, src_frames, edt_frames, t9_plan,
            dino_backend=dino_backend, mask_backend=mask_backend,
        )
    elif mask_spec.get("nep_applicable"):
        nep_r = M.nep(
            src_frames, edt_frames,
            dino_backend=dino_backend,
            per_shot_edit_masks=edit_masks,
            require_masks=True,
            mask_mode=mask_spec.get("score_region", "complement"),
        )
    else:
        nep_r = {
            "nep": None, "per_shot_nep": {}, "n_scored": 0,
            "n_skipped": 0, "n_mask_missing": 0,
            "reason": mask_spec.get("reason") or "NEP not applicable",
        }

    # USP
    usp_alignment = None
    if not shot_count_match:
        usp_r = {
            "usp": 0.0, "per_shot_usp": {}, "n_scored": 0,
            "n_unedited": len(unedited), "n_missing": len(unedited),
            "reason": "edited shot count differs from expected count",
        }
    elif task_id == "T7":
        usp_ids = [int(s["shot_id"]) for s in prepared["expected_slots"]]
        usp_r = M.usp(src_frames, edt_frames, usp_ids, dino_backend=dino_backend)
        usp_alignment = (prepared["alignment"] or {}).get("pairs")
    else:
        usp_r = M.usp(src_frames, edt_frames, unedited, dino_backend=dino_backend)

    # TAC
    if shot_backend == "omnishotcut":
        tac_r = M.temporal_anchor_consistency(
            prepared.get("source_shots") or shots, edited_video_path,
            source_video_path=src_path,
            edited_shots=prepared["detected_shots"],
            edited_shots_from_detection=True,
            expected_order=expected_order,
            detect_source_shots=False,
        )
        tac_r["source_count_from_detection"] = False
    else:
        tac_r = {"tac": None, "shot_count_match": False,
                 "expected_count": len(shots), "edited_count": None,
                 "per_shot_tac": {}, "mean_anchor_error_sec": None,
                 "reason": "shot backend disabled"}

    applicability = metric_applicability(sample)
    for metric, result in (("nep", nep_r), ("usp", usp_r)):
        if not applicability[metric]:
            result[metric] = None
            result["reason"] = "metric not applicable to this instruction"

    # Pack frames for VLM stage
    npz_data = {}
    npz_data.update(_pack_frame_dict("src", src_frames))
    npz_data.update(_pack_frame_dict("edt", edt_frames))
    npz_data.update(_pack_mask_dict("mask", edit_masks))

    scalars = {
        "preproc_schema_version": PREPROC_SCHEMA_VERSION,
        "metric_applicability": applicability,
        "edited_video_path": str(Path(edited_video_path).resolve()),
        "sample_id": sample["sample_id"],
        "task_id": task_id,
        "psq": psq_r,
        "nep": nep_r,
        "usp": usp_r,
        "usp_alignment": usp_alignment,
        "tac": tac_r,
        "mask_spec": mask_spec,
        "mask_hits": mask_hits,
        "t9_plan": t9_plan,
        "applicable": list(applicable),
        "unedited": list(unedited),
        "shot_count_match": shot_count_match,
        "shot_alignment": prepared["alignment"],
        "detected_source_shots": prepared.get("detected_source_shots"),
        "detected_edited_shots": prepared["detected_shots"],
    }
    return npz_data, scalars


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts_json", required=True)
    ap.add_argument("--baseline_dir", required=True)
    ap.add_argument("--videos_root", required=True)
    ap.add_argument("--preproc_dir", required=True)
    ap.add_argument("--backend_dino", default="v2s", choices=["mock", "v2s", "v2b"])
    ap.add_argument("--backend_shot", default="omnishotcut", choices=["none", "omnishotcut"])
    ap.add_argument("--backend_mask", default="sam3", choices=["none", "sam3"])
    ap.add_argument("--backend_psq", default="pyiqa", choices=["mock", "pyiqa"])
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--max_frames_per_shot", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--num_samples", type=int, default=1)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--shard_id", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true",
                    help="Overwrite existing cache files. Otherwise skip.")
    args = ap.parse_args()

    os.makedirs(args.preproc_dir, exist_ok=True)
    prompts = json.load(open(args.prompts_json))
    if args.limit:
        prompts = prompts[:args.limit]
    prompts = prompts[args.shard_id::args.num_shards]

    if not prompts:
        return
    failures = 0
    print(f"Loading DINO backend: {args.backend_dino}", flush=True)
    dino = B.get_dino(args.backend_dino)
    print(f"Loading mask backend: {args.backend_mask}", flush=True)
    mask_backend = B.get_mask(args.backend_mask)
    print(f"Loading quality backend: {args.backend_psq}", flush=True)
    psq_fn = B.get_psq(args.backend_psq)

    for sample in tqdm(prompts, desc=f"preproc s{args.shard_id}"):
        sid = sample["sample_id"]
        # Find K-sample videos
        candidates = []
        if args.num_samples == 1:
            for name in (f"{sid}.mp4", f"{sid}_k0.mp4"):
                p = os.path.join(args.baseline_dir, name)
                if os.path.exists(p):
                    candidates.append((0, p))
                    break
        else:
            for k in range(args.num_samples):
                p = os.path.join(args.baseline_dir, f"{sid}_k{k}.mp4")
                if os.path.exists(p):
                    candidates.append((k, p))
        if len(candidates) != args.num_samples:
            raise FileNotFoundError(f"{sid}: expected {args.num_samples} edited video(s), found {len(candidates)}")

        for k, ev in candidates:
            npz_path = os.path.join(args.preproc_dir, f"{sid}_k{k}.npz")
            scalars_path = os.path.join(args.preproc_dir, f"{sid}_k{k}.scalars.json")
            if not args.overwrite and os.path.exists(npz_path) and os.path.exists(scalars_path):
                try:
                    cached = json.load(open(scalars_path))
                    if int(cached.get("preproc_schema_version", 0)) == PREPROC_SCHEMA_VERSION:
                        continue
                    print(
                        f"[STALE] rebuilding {sid}_k{k}: preproc schema "
                        f"{cached.get('preproc_schema_version', 0)} -> {PREPROC_SCHEMA_VERSION}",
                        flush=True,
                    )
                except Exception:
                    print(f"[STALE] rebuilding unreadable cache {sid}_k{k}", flush=True)
            try:
                npz_data, scalars = _preproc_one(
                    sample, ev, args.videos_root,
                    dino, mask_backend, psq_fn, args.backend_shot,
                    args.stride, args.max_frames_per_shot,
                )
                # HDFS fuse does not support random zip seeks; write to a temp
                # local path then move into place.
                import tempfile, shutil, uuid
                tmp_npz = os.path.join(
                    tempfile.gettempdir(),
                    f"msespace_preproc_{uuid.uuid4().hex}.npz",
                )
                np.savez_compressed(tmp_npz, **npz_data)
                shutil.move(tmp_npz, npz_path)
                with open(scalars_path, "w") as f:
                    json.dump(scalars, f, default=lambda o: None if isinstance(o, np.ndarray) else str(o))
            except Exception as e:
                failures += 1
                print(f"[ERROR] {sid}_k{k}: {type(e).__name__}: {e}", flush=True)
    if failures:
        raise SystemExit(f"{failures} preprocessing sample(s) failed")


if __name__ == "__main__":
    main()
