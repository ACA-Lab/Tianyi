"""Generate 100 DDPM Iris images on MLU590 and score them against IDR0160."""

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("ddpm_iris_256",), required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    output = args.output_dir or Path("outputs") / args.model / "idr0160-mlu590"
    fixtures = json.loads(Path(__file__).with_name("fixtures.json").read_text())
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    subprocess.run(
        [
            ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh",
            "--seed",
            "42",
            "--count",
            str(len(fixtures["samples"])),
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
            "evaluation.idr0160._score",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
