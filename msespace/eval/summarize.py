"""Report SCMR, PSQ/TAC, and Strict/Matched-only conditional metrics."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from .protocol import CONDITIONAL_METRICS, PROTOCOL_VERSION

SCORE_COLUMNS = ["scmr_percent", "psq"]
for _metric in CONDITIONAL_METRICS:
    SCORE_COLUMNS.extend([f"{_metric}_strict", f"{_metric}_matched"])
SCORE_COLUMNS.append("tac")


def summarize(root: Path) -> dict:
    rows = []
    for path in sorted(root.glob("T*/aggregate.json")):
        strict = json.loads(path.read_text())
        matched = json.loads((path.parent / "aggregate_matched_only.json").read_text())
        row = {
            "task_id": strict["task_id"], "n_prompts": strict["n_prompts"],
            "k_samples": strict["k_samples"], "scmr_percent": strict["scmr_percent"],
            "psq": strict["psq_mean"], "tac": strict["tac_mean"],
        }
        for metric in CONDITIONAL_METRICS:
            row[f"{metric}_strict"] = strict[f"{metric}_mean"]
            row[f"{metric}_matched"] = matched[f"{metric}_mean"]
        rows.append(row)
    if not rows:
        raise ValueError(f"No task aggregates in {root}")
    overall = {"task_id": "Macro mean", "n_prompts": sum(r["n_prompts"] for r in rows), "k_samples": rows[0]["k_samples"]}
    for key in SCORE_COLUMNS:
        values = [r[key] for r in rows if r[key] is not None]
        overall[key] = mean(values) if values else None
    run_path = root / "run.json"
    run = json.loads(run_path.read_text()) if run_path.exists() else {}
    result = {
        "protocol_version": PROTOCOL_VERSION,
        "score_type": run.get("score_type", "Qwen3.5-9B"),
        "tasks": rows, "overall": overall,
        "macro_task_counts": {key: sum(r[key] is not None for r in rows) for key in SCORE_COLUMNS},
    }
    fields = ["task_id", "n_prompts", "k_samples", *SCORE_COLUMNS]
    with (root / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows([*rows, overall])
    def fmt(value):
        if value is None:
            return "—"
        return f"{value:.4f}" if isinstance(value, float) else str(value)
    lines = [f"# MSESpace — {result['score_type']}", "",
             "SCMR is a percentage. S/M means Strict/Matched-only; undefined values are omitted.", "",
             "| " + " | ".join(fields) + " |", "| " + " | ".join(["---"] * len(fields)) + " |"]
    lines.extend("| " + " | ".join(fmt(row[field]) for field in fields) + " |" for row in [*rows, overall])
    (root / "summary.md").write_text("\n".join(lines) + "\n")
    (root / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval_root", required=True, type=Path)
    args = parser.parse_args()
    result = summarize(args.eval_root)
    print(json.dumps(result["overall"], indent=2))
    print(f"Reports: {args.eval_root / 'summary.csv'}")


if __name__ == "__main__":
    main()
