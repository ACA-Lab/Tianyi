"""Generate and score 48 Arc2Face outputs using the frozen Commons inputs."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/arc2face-identity")
    )
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    launcher = ROOT / "scripts/run_a100.sh"
    runner = ROOT / "tianyi/models/arc2face/run.sh"
    for command in (
        [
            launcher,
            "a100-cu124-py310",
            "python",
            "-m",
            "evaluation.arc2face_identity._dataset",
        ],
        [runner, "--requests", "/outputs/requests.jsonl"],
        [
            launcher,
            "a100-cu124-arc2face",
            "python",
            "-m",
            "evaluation.arc2face_identity._score",
        ],
    ):
        subprocess.run(command, env=env, check=True)


if __name__ == "__main__":
    main()
