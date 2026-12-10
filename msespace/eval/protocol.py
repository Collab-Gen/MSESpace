"""Sample-level applicability, shared by scoring and reporting.

Applicability depends on the instruction annotations, never on output quality
or shot-count success. An inapplicable metric remains null under both policies.
"""
from __future__ import annotations

from .core import _build_t9_metric_plan, _get_mask_spec

METRICS = ("psq", "ee_v3", "nep", "csep_v3", "usp", "tac")
CONDITIONAL_METRICS = ("ee_v3", "nep", "csep_v3", "usp")
PROTOCOL_VERSION = "MSESpace-generated-qwen35-v1"
PREPROC_SCHEMA_VERSION = 2

TASK_METRICS = {
    "T1": {"ee_v3", "nep", "csep_v3", "usp"},
    "T2": {"ee_v3", "nep", "csep_v3", "usp"},
    "T3": {"ee_v3", "nep", "csep_v3", "usp"},
    "T4": {"ee_v3", "csep_v3"},
    "T5": {"ee_v3", "csep_v3"},
    "T6": {"ee_v3", "nep", "csep_v3"},
    "T7": {"usp"},
    "T8": {"ee_v3", "usp"},
    "T9": {"ee_v3", "nep", "csep_v3", "usp"},
}


def metric_applicability(sample: dict) -> dict[str, bool]:
    edit = sample["edit"]
    task = edit["task_id"]
    allowed = TASK_METRICS[task]
    targets = set(edit.get("applicable_shots", []))
    all_shots = {s["shot_id"] for s in sample["shots"]}
    result = {metric: metric in {"psq", "tac"} for metric in METRICS}
    result["ee_v3"] = "ee_v3" in allowed and bool(targets)
    result["csep_v3"] = "csep_v3" in allowed and len(targets) >= 2
    result["nep"] = "nep" in allowed and bool(_get_mask_spec(sample).get("nep_applicable"))
    result["usp"] = "usp" in allowed and (task == "T7" or bool(all_shots - targets))
    if task == "T9":
        plan = _build_t9_metric_plan(sample) or {}
        units = plan.get("ee_units") or []
        result["ee_v3"] = any(u.get("applicable_shots") for u in units)
        result["csep_v3"] = plan.get("mode") != "independent_per_shot" and any(
            len(set(u.get("applicable_shots") or [])) >= 2 for u in units
        )
        result["nep"] = any(t.get("nep_applicable") for t in plan.get("nep_targets") or [])
    return result
