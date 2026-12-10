#!/usr/bin/env python3
"""Download the checkpoints used by MSESpace from their official hosts."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import urllib.request

QWEN_REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
MODEL_REVISIONS = {
    "sam3": "3c879f39826c281e95690f02c7821c4de09afae7",
    "omnishotcut": "7b59cc525168ea13d36dcf08db6885fd7edc2215",
}
DINO_URL = "https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(os.environ.get(
        "MSESPACE_CKPT_ROOT", str(Path(__file__).resolve().parents[1] / "checkpoints"),
    )))
    parser.add_argument("--models", nargs="+", choices=["qwen35", "dinov2", "sam3", "omnishotcut", "psq"],
                        default=["qwen35", "dinov2", "sam3", "omnishotcut", "psq"])
    args = parser.parse_args()
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    os.environ["MSESPACE_CKPT_ROOT"] = str(root)
    os.environ.setdefault("HF_HOME", str(root / "huggingface"))
    os.environ.setdefault("TORCH_HOME", str(root))
    from huggingface_hub import hf_hub_download, snapshot_download

    metadata_path = root / "downloads.json"
    metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
    for name in args.models:
        print(f"Preparing {name} ...", flush=True)
        if name == "qwen35":
            snapshot_download("Qwen/Qwen3.5-9B", revision=QWEN_REVISION, local_dir=root / "Qwen3.5-9B")
            metadata[name] = {"repository": "Qwen/Qwen3.5-9B", "revision": QWEN_REVISION}
        elif name in {"sam3", "omnishotcut"}:
            repo = "facebook/sam3" if name == "sam3" else "uva-cv-lab/OmniShotCut"
            filename = "sam3.pt" if name == "sam3" else "OmniShotCut_ckpt.pth"
            revision = MODEL_REVISIONS[name]
            hf_hub_download(repo, filename, revision=revision, local_dir=root / name)
            metadata[name] = {"repository": repo, "revision": revision, "filename": filename}
        elif name == "dinov2":
            destination = root / "dinov2" / "dinov2_vits14.pth"
            destination.parent.mkdir(exist_ok=True)
            if not destination.exists():
                temporary = destination.with_suffix(".download")
                try:
                    urllib.request.urlretrieve(DINO_URL, temporary)
                    temporary.replace(destination)
                finally:
                    temporary.unlink(missing_ok=True)
            metadata[name] = {"url": DINO_URL}
        elif name == "psq":
            from msespace.metrics.backends import _make_pyiqa_psq
            _make_pyiqa_psq(device="cpu")
            metadata[name] = {"models": ["musiq", "laion_aes"], "library": "pyiqa==0.1.15.post2"}
        metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Checkpoints are ready in {root}")


if __name__ == "__main__":
    main()
