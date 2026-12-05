"""Animate a reference portrait from a driving video on two A100s."""

import argparse
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import snapshot_download

SOURCE = Path("/opt/tianyi/flashportrait")
MODEL = "FrancisRing/FlashPortrait"
MODEL_REVISION = "2c3aac13d7627a35198e268eb59bf354404d5d80"
WAN = "Wan-AI/Wan2.1-I2V-14B-720P"
WAN_REVISION = "8823af45fcc58a8aa999a54b04be9abc7d2aac98"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--driving", required=True, type=Path)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    checkpoint = snapshot_download(
        MODEL,
        revision=MODEL_REVISION,
        allow_patterns=[
            "transformer.pt",
            "portrait_encoder.pt",
            "pd_fpg.pth",
            "face_det.onnx",
            "face_landmark.onnx",
        ],
    )
    wan = snapshot_download(
        WAN,
        revision=WAN_REVISION,
        allow_patterns=["*.json", "*.pth", "*.safetensors", "google/umt5-xxl/*"],
    )
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as work:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nproc-per-node=2",
                "infer.py",
            ],
            cwd=SOURCE,
            env={
                **os.environ,
                "FLASHPORTRAIT_WAN": wan,
                "FLASHPORTRAIT_CHECKPOINT": checkpoint,
                "FLASHPORTRAIT_REFERENCE": str(args.reference.resolve()),
                "FLASHPORTRAIT_DRIVING": str(args.driving.resolve()),
                "FLASHPORTRAIT_PROMPT": args.prompt,
                "FLASHPORTRAIT_OUTPUT": work,
            },
            check=True,
        )
        (Path(work) / "00000001.mp4").replace(output)


if __name__ == "__main__":
    main()
