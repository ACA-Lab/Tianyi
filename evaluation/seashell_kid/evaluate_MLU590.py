"""Generate and score the FastGAN seashell samples on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("fastgan_shells",))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    model = ROOT / "tianyi/platforms/MLU_590" / args.model
    output = args.output_dir or Path("outputs") / args.model / "seashell_kid_mlu590"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    subprocess.run(
        [
            model / "run.sh",
            "--count",
            "100",
            "--seed",
            "42",
            "--output-dir",
            "/outputs/generated",
        ],
        check=True,
        env=env,
    )
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--clean-fid-cpu",
            "-m",
            "evaluation.seashell_kid.score",
        ],
        check=True,
        env=env,
    )


if __name__ == "__main__":
    main()
