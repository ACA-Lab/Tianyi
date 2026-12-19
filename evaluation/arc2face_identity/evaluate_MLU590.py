"""Generate 48 Arc2Face portraits on MLU590 and score identity similarity."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["arc2face"], required=True)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/arc2face-identity-mlu590")
    )
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    launcher = ROOT / "scripts/run_mlu590.sh"
    runner = ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh"
    for command in (
        [launcher, "--arc2face-score", "-m", "evaluation.arc2face_identity._dataset"],
        [runner, "--requests", "/outputs/requests.jsonl"],
        [
            launcher,
            "--arc2face-score",
            "-m",
            "evaluation.arc2face_identity._score",
            "--device",
            "cpu",
        ],
    ):
        subprocess.run(command, env=env, check=True)


if __name__ == "__main__":
    main()
