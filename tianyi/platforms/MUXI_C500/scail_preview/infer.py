"""Animate a reference image with SCAIL-Preview on one MetaX C500."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from tianyi.models.scail_preview.infer import SOURCE, get_checkpoint


def generate(requests, seed):
    snapshot, checkpoint = get_checkpoint()
    with TemporaryDirectory(prefix="scail-") as directory:
        work = Path(directory)
        tasks = work / "tasks.txt"
        with tasks.open("w", encoding="utf-8") as stream:
            for row in requests:
                prompt = " ".join(row["prompt"].split())
                stream.write(f"{prompt}@@{Path(row['condition']).resolve()}\n")

        subprocess.run(
            [
                sys.executable,
                SOURCE / "generate.py",
                "--model",
                "SCAIL-14B",
                "--ckpt_dir",
                snapshot,
                "--scail_path",
                checkpoint,
                "--scail_config_path",
                SOURCE / "configs/config-14b.json",
                "--txt",
                tasks,
                "--target_w",
                "896",
                "--target_h",
                "512",
                "--sample_solver",
                "unipc",
                "--sample_steps",
                "40",
                "--sample_shift",
                "3.0",
                "--sample_guide_scale",
                "5.0",
                "--base_seed",
                str(seed),
                "--offload_model",
                "true",
                "--save_dir",
                work,
                "--save_file",
                "generated.mp4",
            ],
            env={**os.environ, "SCAIL_LOW_MEMORY_CHECKPOINT_LOAD": "1"},
            check=True,
        )
        for index, row in enumerate(requests):
            output = Path(row["output"])
            output.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(work / f"{index:07d}/generated.mp4", output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--condition", type=Path, help="Directory with ref.jpg and rendered.mp4"
    )
    source.add_argument("--requests", type=Path, help="Ordered JSONL batch")
    parser.add_argument("--prompt", default="")
    parser.add_argument("--output", type=Path, default=Path("/outputs/scail.mp4"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.requests:
        requests = [
            json.loads(line)
            for line in args.requests.read_text().splitlines()
            if line.strip()
        ]
    else:
        requests = [
            dict(prompt=args.prompt, condition=args.condition, output=args.output)
        ]
    generate(requests, args.seed)


if __name__ == "__main__":
    main()
