"""Run the MSESpace two-stage evaluation on one or more local GPUs."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import datetime
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys

from msespace.data import DATA_ROOT, TASKS, load_prompts
from .aggregate import aggregate_task
from .protocol import PROTOCOL_VERSION


def edited_paths(root: Path, sample_id: str, count: int) -> list[Path]:
    if count == 1:
        for name in (f"{sample_id}.mp4", f"{sample_id}_k0.mp4"):
            if (root / name).is_file():
                return [root / name]
    paths = [root / f"{sample_id}_k{k}.mp4" for k in range(count)]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing edited video(s): " + ", ".join(missing))
    return paths


def _fingerprint(path: Path) -> dict:
    stat = path.stat()
    return {"path": str(path.resolve()), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--edited-dir", type=Path, required=True, help="Directory containing T1/ ... T9/")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--name", default="my_editor", help="Name of the evaluated video editor")
    parser.add_argument("--tasks", nargs="+", choices=list(TASKS), default=list(TASKS))
    parser.add_argument("--num-samples", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0, help="First N prompts per task, before sharding; 0 = all")
    parser.add_argument("--gpus", default=None, help="Comma-separated CUDA devices; default: first visible GPU")
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--max-frames-per-shot", type=int, default=6)
    parser.add_argument("--resume", action="store_true", help="Continue an identical run after interruption")
    parser.add_argument("--mock", action="store_true", help="CPU pipeline check only; scores are NOT benchmark results")
    args = parser.parse_args()
    if args.num_samples < 1 or args.limit < 0 or args.stride < 1 or args.max_frames_per_shot < 1:
        parser.error("Sample count, stride, and frame limit must be positive; limit must be nonnegative")
    args.tasks = list(dict.fromkeys(args.tasks))
    if args.mock:
        devices = [""]
    else:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")
        devices = (args.gpus or visible[0]).split(",")
        if any(not device.strip() for device in devices) or len(set(devices)) != len(devices):
            parser.error("--gpus must list distinct visible CUDA devices")
    base = args.data_root.resolve()
    edited = args.edited_dir.resolve()
    output = args.output_dir.resolve()
    if output == edited or output in edited.parents or output == base or output in base.parents:
        parser.error("Use a separate result directory")

    selected = {}
    inputs = []
    for task in args.tasks:
        prompt_path = base / "prompts" / f"{task}.json"
        records = load_prompts(prompt_path, task)
        if args.limit:
            records = records[:args.limit]
        selected[task] = records
        inputs.append(_fingerprint(prompt_path))
        for sample in records:
            source = base / "videos" / sample["source_video"]
            if not source.is_file():
                raise FileNotFoundError(f"Missing source video: {source}")
            inputs.append(_fingerprint(source))
            inputs.extend(_fingerprint(p) for p in edited_paths(edited / task, sample["sample_id"], args.num_samples))
    settings = {key: value for key, value in sorted(os.environ.items()) if key.startswith("QWEN35_") or key in {
        "MSESPACE_CKPT_ROOT", "DINOV2_LOCAL_PATH", "SAM3_CKPT", "OMNISHOTCUT_CKPT",
        "EE_V3_FRAME_PAIRS",
    }}
    code_hash = hashlib.sha256()
    for path in sorted(Path(__file__).resolve().parents[1].rglob("*.py")):
        code_hash.update(path.relative_to(Path(__file__).resolve().parents[1]).as_posix().encode())
        code_hash.update(path.read_bytes())
    config = {
        "release": "MSESpace-0.2.0", "protocol_version": PROTOCOL_VERSION,
        "implementation_sha256": code_hash.hexdigest(), "name": args.name,
        "data_root": str(args.data_root.resolve()), "edited_dir": str(edited),
        "tasks": args.tasks, "num_samples": args.num_samples, "limit": args.limit,
        "stride": args.stride, "max_frames_per_shot": args.max_frames_per_shot,
        "mock": args.mock, "inputs": inputs, "settings": settings,
    }
    run_path = output / "run.json"
    if args.resume:
        if not run_path.is_file() or json.loads(run_path.read_text())["config"] != config:
            raise ValueError("Resume configuration or input files differ; choose a new output directory")
    elif output.exists() and any(output.iterdir()):
        raise ValueError("Output directory is not empty; use a new directory or --resume for the same run")
    if not args.mock:
        from .preflight import check_environment
        check_environment()
    output.mkdir(parents=True, exist_ok=True)
    if not args.resume:
        versions = {}
        for package in ["msespace", "torch", "torchvision", "transformers", "timm", "pyiqa", "sam3", "omnishotcut"]:
            try:
                versions[package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                pass
        run_path.write_text(json.dumps({
            "config": config, "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "python": sys.version, "packages": versions,
            "score_type": "MOCK_ONLY" if args.mock else "Qwen3.5-9B",
        }, indent=2) + "\n")
    print("MSESpace — " + ("MOCK PIPELINE CHECK (not benchmark scores)" if args.mock else "local Qwen3.5 evaluation"), flush=True)
    log_dir = output / "logs"
    log_dir.mkdir(exist_ok=True)

    def invoke(stage: str, task: str, shard: int, shards: int):
        common = ["--prompts_json", str(base / "prompts" / f"{task}.json"),
                  "--preproc_dir", str(output / "cache" / task),
                  "--num_samples", str(args.num_samples), "--limit", str(args.limit),
                  "--num_shards", str(shards), "--shard_id", str(shard)]
        if stage == "preprocess":
            extra = ["--baseline_dir", str(edited / task), "--videos_root", str(base / "videos"),
                     "--stride", str(args.stride), "--max_frames_per_shot", str(args.max_frames_per_shot)]
            if args.mock:
                extra += ["--backend_dino", "mock", "--backend_mask", "none",
                          "--backend_psq", "mock", "--backend_shot", "none"]
        else:
            extra = ["--output_dir", str(output / task), "--baseline", args.name,
                     "--snapshot_id", PROTOCOL_VERSION + ("-mock" if args.mock else ""),
                     "--backend_vlm", "mock" if args.mock else "qwen35"]
            if args.resume:
                extra.append("--resume")
        environment = dict(os.environ, CUDA_VISIBLE_DEVICES=devices[shard], VLM_MAX_WORKERS="1")
        log_path = log_dir / f"{task}_{stage}_s{shard}.log"
        print(f"{stage}: {task} shard {shard + 1}/{shards}; log: {log_path}", flush=True)
        with log_path.open("w") as stream:
            process = subprocess.run([sys.executable, "-m", f"msespace.eval.{stage}", *common, *extra],
                                     env=environment, stdout=stream, stderr=subprocess.STDOUT)
        if process.returncode:
            raise RuntimeError(f"{task} {stage} failed (exit {process.returncode}); see {log_path}")

    for stage in ("preprocess", "judge"):
        for task in args.tasks:
            shards = min(len(devices), len(selected[task]))
            with ThreadPoolExecutor(max_workers=shards) as pool:
                futures = [pool.submit(invoke, stage, task, shard, shards) for shard in range(shards)]
                for future in futures:
                    future.result()
    for task in args.tasks:
        result = aggregate_task(output / task, args.num_samples)
        if result["n_prompts"] != len(selected[task]):
            raise RuntimeError(f"Incomplete results for {task}: {result['n_prompts']}/{len(selected[task])}")
    subprocess.run([sys.executable, "-m", "msespace.eval.summarize", "--eval_root", str(output)], check=True)
    print(f"Finished. Results: {output / 'summary.csv'}", flush=True)


if __name__ == "__main__":
    main()
