"""Generate and score the 100 fixed ImageNet classes on MLU590."""

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        choices=("terdit_600m", "pixnerd_xl_p16", "jit_b_fd_sim"),
        required=True,
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--checkpoint", help="JiT-B FD-SIM checkpoint inside the container"
    )
    args = parser.parse_args()

    model = ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh"
    manifest = json.loads(Path(__file__).with_name("references.json").read_text())
    labels = [str(row["label"]) for row in manifest["references"]]
    inputs = (
        ["--count", str(len(labels))]
        if args.model == "pixnerd_xl_p16"
        else ["--class-labels", *labels]
    )
    if args.checkpoint:
        if args.model != "jit_b_fd_sim":
            parser.error("--checkpoint is only supported for jit_b_fd_sim")
        inputs.extend(["--checkpoint", args.checkpoint])
    base = args.output_dir or Path("outputs") / args.model
    output = base / "imagenet100-mlu590"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    subprocess.run(
        [model, *inputs, "--output-dir", "/outputs/generated"],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--clean-fid",
            "-m",
            "evaluation.imagenet100._score",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
