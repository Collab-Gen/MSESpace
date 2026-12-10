"""Equal-weight prompt/task aggregation with output-level count gating."""
from __future__ import annotations
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean, stdev

from .protocol import METRICS, CONDITIONAL_METRICS, PROTOCOL_VERSION


def _stats(values):
    return (mean(values) if values else None, stdev(values) if len(values) > 1 else None)


def aggregate_prompt(results: list[dict]) -> dict:
    if not results:
        raise ValueError("No outputs for this prompt")
    first = results[0]
    if any((r["sample_id"], r["task_id"]) != (first["sample_id"], first["task_id"]) for r in results):
        raise ValueError("Cannot combine outputs from different prompts")
    if len({r["k"] for r in results}) != len(results):
        raise ValueError("Duplicate output index")
    matched = [r for r in results if r["shot_count_match"]]
    row = {
        "sample_id": first["sample_id"], "task_id": first["task_id"],
        "protocol_version": PROTOCOL_VERSION, "k_count": len(results),
        "n_matched_outputs": len(matched), "scmr": len(matched) / len(results),
    }
    for metric in METRICS:
        strict = [r[metric] for r in results if r[metric] is not None]
        conditional = [r[metric] for r in matched if r[metric] is not None] if metric in CONDITIONAL_METRICS else strict
        row[f"{metric}_mean"], row[f"{metric}_std"] = _stats(strict)
        row[f"{metric}_matched_mean"], row[f"{metric}_matched_std"] = _stats(conditional)
        row[f"{metric}_n_outputs"] = len(strict)
        row[f"{metric}_matched_n_outputs"] = len(conditional)
    return row


def aggregate_task(directory: Path, expected_k: int = 1) -> dict:
    grouped = defaultdict(list)
    for path in sorted(directory.glob("*.eval.json")):
        result = json.loads(path.read_text())
        if result.get("protocol_version") != PROTOCOL_VERSION:
            raise ValueError(f"Result uses a different evaluation protocol: {path}")
        grouped[result["sample_id"]].append(result)
    if not grouped:
        raise ValueError(f"No per-output results to aggregate: {directory}")
    all_results = [r for rows in grouped.values() for r in rows]
    metadata_keys = ("baseline", "snapshot_id", "task_id")
    identities = {tuple(r[k] for k in metadata_keys) for r in all_results}
    if len(identities) != 1:
        raise ValueError("Results mix tasks, editors, or snapshots")
    prompts = []
    for sid, results in grouped.items():
        if len(results) != expected_k or {r["k"] for r in results} != set(range(expected_k)):
            raise ValueError(f"{sid}: expected exactly K={expected_k} outputs")
        row = aggregate_prompt(results)
        (directory / f"{sid}.agg.json").write_text(json.dumps(row, indent=2) + "\n")
        prompts.append(row)
    result = dict(zip(metadata_keys, identities.pop()))
    result.update(
        protocol_version=PROTOCOL_VERSION, aggregation_policy="strict",
        n_prompts=len(prompts), k_samples=expected_k,
        n_outputs=len(all_results),
        n_matched_outputs=sum(r["n_matched_outputs"] for r in prompts),
        scmr=mean(r["scmr"] for r in prompts),
    )
    result["scmr_percent"] = 100 * result["scmr"]
    conditional_result = dict(result, aggregation_policy="matched_only")
    for metric in METRICS:
        strict = [r[f"{metric}_mean"] for r in prompts if r[f"{metric}_mean"] is not None]
        conditional = [r[f"{metric}_matched_mean"] for r in prompts if r[f"{metric}_matched_mean"] is not None]
        result[f"{metric}_mean"], result[f"{metric}_std"] = _stats(strict)
        result[f"{metric}_n"] = len(strict)
        conditional_result[f"{metric}_mean"], conditional_result[f"{metric}_std"] = _stats(conditional)
        conditional_result[f"{metric}_n"] = len(conditional)
    (directory / "aggregate.json").write_text(json.dumps(result, indent=2) + "\n")
    (directory / "aggregate_matched_only.json").write_text(json.dumps(conditional_result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--num-samples", type=int, default=1)
    args = parser.parse_args()
    print(json.dumps(aggregate_task(args.output_dir, args.num_samples), indent=2))


if __name__ == "__main__":
    main()
