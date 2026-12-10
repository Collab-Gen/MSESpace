"""Evaluate cached videos with the local Qwen3.5 judge."""
from __future__ import annotations
import argparse
import datetime
import json
import os

import numpy as np
from tqdm import tqdm

from msespace import metrics as M
from msespace.metrics import backends as B
from msespace.eval.core import (
    _vlm_instruction_for_applicable_shots,
    _score_t9_vlm_metrics,
)
from .protocol import PREPROC_SCHEMA_VERSION, PROTOCOL_VERSION, metric_applicability
from .aggregate import aggregate_prompt, aggregate_task


RUN_EVAL_METRICS = ("psq", "ee_v3", "nep", "csep_v3", "usp", "tac")

def _unpack_frame_dict(npz, prefix: str) -> dict[int, np.ndarray]:
    ids = npz[f"{prefix}_shot_ids"].tolist()
    return {int(k): npz[f"{prefix}_{k}"] for k in ids}


def _unpack_mask_dict(npz, prefix: str) -> dict[int, np.ndarray] | None:
    ids = npz[f"{prefix}_shot_ids"].tolist()
    if not ids:
        return None
    return {int(k): npz[f"{prefix}_{k}"] for k in ids}


def _score_vlm(sample: dict, scalars: dict, src_frames, edt_frames,
               vlm_backend) -> dict:
    edit = sample["edit"]
    task_id = edit["task_id"]
    target_phrase = edit["target_phrase"]
    instruction = edit["instruction"]
    applicable = scalars["applicable"]
    t9_plan = scalars.get("t9_plan")

    mask_spec = scalars["mask_spec"]
    applicability = metric_applicability(sample)

    if not scalars.get("shot_count_match", True):
        ee3_r = {
            "ee": 0.0 if applicability["ee_v3"] else None, "per_shot": {}, "n_applicable": len(applicable),
            "n_missing": len(applicable),
            "reason": "edited shot count differs from expected count",
        }
        csep3_r = {
            "csep": 0.0 if applicability["csep_v3"] else None,
            "coverage": 0.0 if applicability["csep_v3"] else None,
            "consistency": 0.0 if applicability["csep_v3"] else None,
            "n_applicable": len(applicable),
            "reason": "edited shot count differs from expected count",
        }
    elif t9_plan is not None:
        ee3_r, csep3_r = _score_t9_vlm_metrics(
            src_frames, edt_frames, sample, t9_plan, [vlm_backend]
        )
    elif task_id in {"T7"} or (mask_spec or {}).get("edit_type") == "transition_style":
        ee3_r = {"ee": None, "per_shot": {}, "n_applicable": 0,
                 "reason": f"task {task_id} not v3-applicable"}
        csep3_r = {"csep": None, "coverage": None, "consistency": None,
                   "n_applicable": 0}
    else:
        vlm_instruction = _vlm_instruction_for_applicable_shots(
            sample, instruction, [int(s) for s in applicable]
        )
        ee3_r = M.ee_v3(
            src_frames, edt_frames, applicable, vlm_instruction, target_phrase,
            vlm_backend=vlm_backend,
        )
        per_shot_ee3 = {k: v["ee"] for k, v in (ee3_r.get("per_shot") or {}).items()}
        csep3_r = M.csep_v3(
            edt_frames, applicable, per_shot_ee3, vlm_instruction,
            vlm_backend=vlm_backend,
        ) if applicability["csep_v3"] else {"csep": None, "coverage": None, "consistency": None}
    return ee3_r, csep3_r


def _build_eval_json(sample: dict, scalars: dict, ee3_r: dict, csep3_r: dict,
                     baseline: str, snapshot_id: str, edited_video_path: str,
                     k: int) -> dict:
    psq_r = scalars["psq"]
    nep_r = scalars["nep"]
    usp_r = scalars["usp"]
    tac_r = scalars["tac"]
    mask_spec = scalars["mask_spec"]
    task_id = scalars["task_id"]
    legacy_mask_query = "; ".join(
        (mask_spec.get("source_queries") or []) + (mask_spec.get("edited_queries") or [])
    ) or None

    result = {
        "sample_id": sample["sample_id"],
        "video_id": sample["video_id"],
        "task_id": task_id,
        "baseline": baseline,
        "snapshot_id": snapshot_id,
        "protocol_version": PROTOCOL_VERSION,
        "edited_video_path": edited_video_path,
        "k": k,
        "shot_count_match": bool(scalars.get("shot_count_match", True)),
        "psq": psq_r.get("psq"),
        "ee_v3": ee3_r.get("ee"),
        "nep": nep_r.get("nep"),
        "csep_v3": csep3_r.get("csep"),
        "csep_v3_coverage": csep3_r.get("coverage"),
        "csep_v3_consistency": csep3_r.get("consistency"),
        "usp": usp_r.get("usp"),
        "tac": tac_r.get("tac"),
        "extra": {
            "ee_v3_per_shot": {str(k): v.get("ee") for k, v in (ee3_r.get("per_shot") or {}).items()},
            "ee_v3_frame_scores": {
                str(k): v.get("frames") or []
                for k, v in (ee3_r.get("per_shot") or {}).items()
            },
            "csep_v3_pair_scores": csep3_r.get("pair_scores") or {},
            "nep_per_shot": nep_r.get("per_shot_nep"),
            "nep_n_scored": nep_r.get("n_scored"),
            "nep_n_skipped": nep_r.get("n_skipped"),
            "nep_n_mask_missing": nep_r.get("n_mask_missing"),
            "nep_mask_mode": nep_r.get("mask_mode") or mask_spec.get("score_region"),
            "nep_reason": nep_r.get("reason"),
            "usp_per_shot": usp_r.get("per_shot_usp"),
            "usp_n_scored": usp_r.get("n_scored"),
            "usp_n_unedited": usp_r.get("n_unedited"),
            "usp_n_missing": usp_r.get("n_missing"),
            "usp_reason": usp_r.get("reason"),
            "usp_t7_alignment": scalars.get("usp_alignment"),
            "tac_per_shot": tac_r.get("per_shot_tac") or {},
            "tac_shot_count_match": tac_r.get("shot_count_match"),
            "tac_expected_count": tac_r.get("expected_count"),
            "tac_edited_count": tac_r.get("edited_count"),
            "tac_mean_anchor_error_sec": tac_r.get("mean_anchor_error_sec"),
            "tac_reason": tac_r.get("reason"),
            "shot_alignment": scalars.get("shot_alignment"),
            "detected_edited_shots": scalars.get("detected_edited_shots"),
            "mask_queries": mask_spec,
            "mask_query": legacy_mask_query,
            "mask_hits": scalars.get("mask_hits") or {},
            "t9_metric_plan": scalars.get("t9_plan"),
            "ee_v3_t9_units": ee3_r.get("t9_units") or [],
            "csep_v3_t9_units": csep3_r.get("t9_units") or [],
            "nep_t9_targets": nep_r.get("t9_targets") or [],
        },
    }
    applicability = metric_applicability(sample)
    result["metric_applicability"] = applicability
    for metric in RUN_EVAL_METRICS:
        if not applicability[metric]:
            result[metric] = None
    if not applicability["csep_v3"]:
        result["csep_v3_coverage"] = result["csep_v3_consistency"] = None
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts_json", required=True)
    ap.add_argument("--preproc_dir", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--snapshot_id", default="ad-hoc")
    ap.add_argument("--backend_vlm", default="qwen35",
                    choices=["mock", "qwen35"])
    ap.add_argument("--vlm_model_id", default=None,
                    help="Overrides model_id passed to the backend factory")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--num_samples", type=int, default=1)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--shard_id", type=int, default=0)
    ap.add_argument(
        "--resume", action="store_true",
        help="Reuse valid existing .eval.json files and request only missing samples.",
    )
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    failure_path = os.path.join(
        args.output_dir,
        f"failed_s{args.shard_id}_of_{args.num_shards}.jsonl",
    )
    # This file describes failures from the current shard invocation only.
    # A successful resume must not leave a stale failure from an earlier run.
    if os.path.exists(failure_path):
        os.remove(failure_path)

    def record_failure(sample_id: str, k: int | None, stage: str, exc) -> None:
        row = {
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "sample_id": sample_id,
            "k": k,
            "task_id": os.path.splitext(os.path.basename(args.prompts_json))[0],
            "backend_vlm": args.backend_vlm,
            "vlm_model_id": args.vlm_model_id,
            "shard_id": args.shard_id,
            "num_shards": args.num_shards,
            "stage": stage,
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
        # One process owns each shard-specific file, so append+flush is safe.
        with open(failure_path, "a") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    prompts = json.load(open(args.prompts_json))
    if args.limit:
        prompts = prompts[:args.limit]
    prompts = prompts[args.shard_id::args.num_shards]

    if not prompts:
        return
    vlm_kwargs = {}
    if args.vlm_model_id:
        vlm_kwargs["model_id"] = args.vlm_model_id
    vlm = B.get_vlm(args.backend_vlm, **vlm_kwargs)

    per_sample_aggs = []
    invocation_failures = 0
    for sample in tqdm(prompts, desc=f"vlm s{args.shard_id}"):
        sid = sample["sample_id"]
        # Find K-sample cache files
        candidates = []
        if args.num_samples == 1:
            for k in range(1):  # try k=0
                nz = os.path.join(args.preproc_dir, f"{sid}_k{k}.npz")
                sc = os.path.join(args.preproc_dir, f"{sid}_k{k}.scalars.json")
                if os.path.exists(nz) and os.path.exists(sc):
                    candidates.append((k, nz, sc))
        else:
            for k in range(args.num_samples):
                nz = os.path.join(args.preproc_dir, f"{sid}_k{k}.npz")
                sc = os.path.join(args.preproc_dir, f"{sid}_k{k}.scalars.json")
                if os.path.exists(nz) and os.path.exists(sc):
                    candidates.append((k, nz, sc))
        if len(candidates) != args.num_samples:
            raise FileNotFoundError(f"{sid}: expected {args.num_samples} caches, found {len(candidates)}; rerun preprocessing")

        sample_rs = []
        for k, nz_p, sc_p in candidates:
            eval_path = os.path.join(args.output_dir, f"{sid}_k{k}.eval.json")
            if args.resume and os.path.exists(eval_path):
                try:
                    cached = json.load(open(eval_path))
                    if cached.get("sample_id") != sid or int(cached.get("k", -1)) != k or cached.get("protocol_version") != PROTOCOL_VERSION:
                        raise ValueError("existing eval identity does not match requested sample")
                    sample_rs.append(cached)
                    continue
                except Exception as e:
                    # A corrupt or mismatched cache is not reusable; record it
                    # and immediately recompute this sample below.
                    record_failure(sid, k, "resume_cache_validation", e)
            try:
                with np.load(nz_p, allow_pickle=False) as npz:
                    src_frames = _unpack_frame_dict(npz, "src")
                    edt_frames = _unpack_frame_dict(npz, "edt")
                scalars = json.load(open(sc_p))
                if int(scalars.get("preproc_schema_version", 0)) != PREPROC_SCHEMA_VERSION:
                    raise RuntimeError(
                        "stale cache; rerun msespace.eval.preprocess "
                        "to apply edited-shot detection and count gating"
                    )
            except Exception as e:
                print(f"[ERROR] load {sid}_k{k}: {e}", flush=True)
                record_failure(sid, k, "load_preproc", e)
                invocation_failures += 1
                continue

            try:
                ee3_r, csep3_r = _score_vlm(sample, scalars, src_frames, edt_frames, vlm)
                r = _build_eval_json(
                    sample, scalars, ee3_r, csep3_r,
                    args.baseline, args.snapshot_id,
                    edited_video_path=scalars["edited_video_path"], k=k,
                )
            except Exception as e:
                print(f"[ERROR] {sid}_k{k} vlm: {type(e).__name__}: {e}", flush=True)
                record_failure(sid, k, "vlm_request", e)
                invocation_failures += 1
                continue
            with open(eval_path, "w") as f:
                json.dump(r, f, indent=2)
            sample_rs.append(r)

        if sample_rs:
            agg_p = aggregate_prompt(sample_rs)
            with open(os.path.join(args.output_dir, f"{sid}.agg.json"), "w") as f:
                json.dump(agg_p, f, indent=2)
            per_sample_aggs.append(agg_p)

    if invocation_failures:
        raise SystemExit(
            f"{invocation_failures} sample(s) failed in shard "
            f"{args.shard_id}/{args.num_shards}; see {failure_path}"
        )
    if per_sample_aggs and args.num_shards == 1:
        from pathlib import Path
        aggregate_task(Path(args.output_dir), args.num_samples)
    print(f"Completed shard {args.shard_id}/{args.num_shards}: {len(per_sample_aggs)} prompts")


if __name__ == "__main__":
    main()
