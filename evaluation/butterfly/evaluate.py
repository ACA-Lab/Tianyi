"""Generate 100 butterfly images and score their distribution against the NHM test specimens."""

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Directory under tianyi/models")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    model = Path("tianyi/models") / args.model
    config = model / "config.json"
    profile = json.loads((ROOT / config).read_text())["evaluation"]["profile"]
    output = (args.output_dir or Path("outputs") / args.model / "butterfly").resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    subprocess.run(
        [
            ROOT / model / "run.sh",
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
    python = "/opt/vbench/bin/python" if profile == "a100-cu117-eval" else "python3"
    subprocess.run(
        [
            ROOT / "scripts/run_a100.sh",
            profile,
            "env",
            "CUDA_VISIBLE_DEVICES=",
            "OMP_NUM_THREADS=4",
            "OPENBLAS_NUM_THREADS=4",
            python,
            "-m",
            "evaluation.butterfly._score",
            config,
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
