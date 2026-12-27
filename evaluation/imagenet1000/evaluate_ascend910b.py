"""Generate all ImageNet classes on Ascend 910B and score them on CPU."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL = "lightningdit_xl_64ep"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=[MODEL], required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    output = (
        args.output_dir or ROOT / "outputs" / args.model / "imagenet1000_ascend910b"
    )
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    launcher = ROOT / "tianyi/platforms/Ascend_910B" / args.model / "run.sh"
    subprocess.run(
        [
            launcher,
            "--seed",
            "42",
            "--count",
            "1000",
            "--output-dir",
            "/outputs/generated",
        ],
        check=True,
        env=env,
    )
    subprocess.run(
        [
            "bash",
            ROOT / "scripts/run_ascend910b.sh",
            "-m",
            "evaluation.imagenet1000._score",
            "--device",
            "cpu",
        ],
        check=True,
        env=env,
    )


if __name__ == "__main__":
    main()
