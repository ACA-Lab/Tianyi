"""Evaluate LoGeR on two RGB-D frames from 7-Scenes Chess on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("loger",), required=True)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/loger-mlu590"
    )
    args = parser.parse_args()
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--loger",
            "-c",
            "from evaluation.seven_scenes_depth.score import main; "
            "from tianyi.platforms.MLU_590.loger import infer; main(infer)",
            "--model",
            args.model,
            "--output-dir",
            "/outputs",
        ],
        env={**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())},
        check=True,
    )


if __name__ == "__main__":
    main()
