"""Score PixNerd samples against the fixed 100-class ImageNet subset."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.imagenet100.evaluate import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["pixnerd_xl_p16"], required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "imagenet100_ascend910b"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    if not args.score_only:
        runner = ROOT / "tianyi/platforms/Ascend_910B" / args.model / "run.sh"
        subprocess.run(
            [
                runner,
                "--count",
                "100",
                "--seed",
                "42",
                "--output-dir",
                "/outputs/generated",
            ],
            env=env,
            check=True,
        )
    env["TIANYI_ASCEND_PYTHONPATH"] = "/opt/parquet19"
    subprocess.run(
        [
            "bash",
            ROOT / "scripts/run_ascend910b.sh",
            "-m",
            "evaluation.imagenet100._score",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
