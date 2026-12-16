"""Evaluate the 53 Obama DDPM portraits on MLU590."""

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["obama_ddpm"])
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/obama_ddpm"))
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    fixtures = json.loads(Path(__file__).with_name("references.json").read_text())
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    subprocess.run(
        [
            ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh",
            "--seed",
            "42",
            "--count",
            str(len(fixtures)),
            "--output-dir",
            "/outputs/generated",
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--clean-fid-no-tf32",
            "-m",
            "evaluation.obama_portraits._score_MLU590",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
