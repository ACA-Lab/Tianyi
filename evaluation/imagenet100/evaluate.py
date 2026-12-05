"""Generate and score the 100-class ImageNet evaluation for JiT-B FD-SIM."""

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/jit_b_fd_sim_eval")
    )
    parser.add_argument("--checkpoint", help="Checkpoint path inside the container")
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    if not args.score_only:
        manifest = json.loads(Path(__file__).with_name("references.json").read_text())
        subprocess.run(
            [
                ROOT / "tianyi/models/jit_b_fd_sim/run.sh",
                "--output-dir",
                "/outputs/generated",
                "--seed",
                "42",
                "--class-labels",
                *(str(row["label"]) for row in manifest["references"]),
                *(["--checkpoint", args.checkpoint] if args.checkpoint else []),
            ],
            env=env,
            check=True,
        )
    subprocess.run(
        [
            ROOT / "scripts/run_a100.sh",
            "a100-cu124-parquet19-cpu",
            "env",
            "OMP_NUM_THREADS=4",
            "OPENBLAS_NUM_THREADS=4",
            "python",
            "-m",
            "evaluation.imagenet100._score",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
