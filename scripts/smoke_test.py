#!/usr/bin/env python3
"""Exercise all nine tasks with bundled videos, on CPU and without checkpoints."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from msespace.data import DATA_ROOT, TASKS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="msespace-smoke-") as temporary:
        root = Path(temporary)
        for task in TASKS:
            sample = json.loads((args.data_root / "prompts" / f"{task}.json").read_text())[0]
            destination = root / "edited" / task / f"{sample['sample_id']}_k0.mp4"
            destination.parent.mkdir(parents=True)
            shutil.copyfile(args.data_root / "videos" / sample["source_video"], destination)
        subprocess.run([
            sys.executable, "-m", "msespace.eval.run", "--mock", "--data-root", str(args.data_root),
            "--edited-dir", str(root / "edited"), "--output-dir", str(root / "results"),
            "--limit", "1", "--max-frames-per-shot", "2", "--name", "smoke",
        ], check=True)
        for task in TASKS:
            aggregate = json.loads((root / "results" / task / "aggregate.json").read_text())
            assert aggregate["n_prompts"] == 1, (task, aggregate)
            assert aggregate["scmr"] == 1.0
            assert (root / "results" / task / "aggregate_matched_only.json").is_file()
        print("PASS: all nine tasks completed; mock scores are not benchmark results.")


if __name__ == "__main__":
    main()
