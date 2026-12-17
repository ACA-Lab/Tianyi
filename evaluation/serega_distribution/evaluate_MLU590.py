"""Compare 100 Serega images with the 13 Wikimedia Commons portraits."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["serega_image_1_mini"], required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()

    output = args.output_dir or ROOT / "outputs" / args.model / "distribution-mlu590"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    if not args.score_only:
        runner = ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh"
        subprocess.run(
            [
                runner,
                "--seed",
                "42",
                "--count",
                "100",
                "--output-dir",
                "/outputs/generated",
            ],
            env=env,
            check=True,
        )
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--clean-fid-cpu",
            "-m",
            "evaluation.serega_distribution.score",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
