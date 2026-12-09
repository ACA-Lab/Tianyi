"""Evaluate a model on the 100-class ImageNet validation subset on MetaX C500."""

import argparse
import json
import os
import subprocess
from pathlib import Path

from evaluation.imagenet100.evaluate import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", choices=("pixnerd_xl_p16", "jit_b_fd_sim"), default="pixnerd_xl_p16"
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--checkpoint", help="JiT-B checkpoint path inside the container"
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    if args.checkpoint and args.model != "jit_b_fd_sim":
        parser.error("--checkpoint is only used by jit_b_fd_sim")
    output = args.output_dir or ROOT / "outputs" / args.model / "muxic500"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    if not args.score_only:
        model_args = ["--count", "100"]
        if args.model == "jit_b_fd_sim":
            manifest = json.loads(
                Path(__file__).with_name("references.json").read_text()
            )
            model_args = [
                "--class-labels",
                *(str(row["label"]) for row in manifest["references"]),
            ]
            if args.checkpoint:
                model_args.extend(["--checkpoint", args.checkpoint])
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MUXI_C500" / args.model / "run.sh",
                "--seed",
                "42",
                "--output-dir",
                "/outputs/generated",
                *model_args,
            ],
            env=env,
            check=True,
        )
    env["TIANYI_MUXI_PYTHONPATH"] = (
        "/opt/tianyi/wam:/opt/tianyi/clean-fid:/opt/tianyi/benchmark-data"
    )
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "--cpu",
            "-m",
            "evaluation.imagenet100._score",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
