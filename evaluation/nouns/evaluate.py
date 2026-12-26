"""Evaluate 10,000 HuggingNFT outputs against the frozen CC0 Nouns collection."""

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", required=True, help="Model directory under tianyi/models"
    )
    parser.add_argument("--output-dir", type=Path)
    phase = parser.add_mutually_exclusive_group()
    phase.add_argument("--generate-only", action="store_true")
    phase.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    model = ROOT / "tianyi/models" / args.model
    config = json.loads((model / "config.json").read_text())
    output = (args.output_dir or Path("outputs") / args.model / "nouns").resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    if not args.score_only:
        subprocess.run(
            [
                model / "run.sh",
                "--count",
                "10000",
                "--seed",
                "42",
                "--output-dir",
                "/outputs/generated",
            ],
            check=True,
            env=env,
        )
    if args.generate_only:
        return
    command = [ROOT / "scripts/run_a100.sh", "a100-cu124-huggingnft"]
    if config.get("blas_threads"):
        command.extend(
            [
                "env",
                *(
                    f"{key}={config['blas_threads']}"
                    for key in (
                        "OPENBLAS_NUM_THREADS",
                        "OMP_NUM_THREADS",
                        "MKL_NUM_THREADS",
                    )
                ),
            ]
        )
    command.extend(
        [
            "python",
            "-m",
            "evaluation.nouns._score",
            str(config["feature_raster"]),
            "--batch-size",
            str(config.get("score_batch_size", 64)),
        ]
    )
    subprocess.run(command, check=True, env=env)


if __name__ == "__main__":
    main()
