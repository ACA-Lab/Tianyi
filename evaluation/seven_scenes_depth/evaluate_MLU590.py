"""Evaluate relative depth on two 7-Scenes Chess frames on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("loger", "stream3r"), required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / f"{args.model}-mlu590"
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            f"--{args.model}",
            "-c",
            "from evaluation.seven_scenes_depth.score import main; "
            f"from tianyi.platforms.MLU_590.{args.model} import infer; main(infer)",
            "--model",
            args.model,
            "--output-dir",
            "/outputs",
        ],
        env={**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())},
        check=True,
    )


if __name__ == "__main__":
    main()
