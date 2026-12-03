"""Run the Wan2.1 VACE reference-image CLI for one request or a JSONL batch."""

import json
import subprocess
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

from tianyi.models.video_diffusion import read_requests


def main():
    requests = read_requests(__doc__, image_conditioned=True)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    checkpoint = snapshot_download(**config["checkpoint"])
    command = [
        sys.executable,
        "/opt/tianyi/wan21/generate.py",
        *config["arguments"],
        "--ckpt_dir",
        checkpoint,
    ]
    for row in requests:
        output = Path(row["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                *command,
                "--prompt",
                row["prompt"],
                "--base_seed",
                str(row["seed"]),
                "--src_ref_images",
                row["image"],
                "--save_file",
                output,
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
