"""Generate and score six views of each of the 100 frozen GSO objects."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/zero123plus_v11/gso100"
    )
    output = parser.parse_args().output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    launcher = ROOT / "scripts/run_a100.sh"
    commands = [
        [
            launcher,
            "a100-cu117-vbench-cpu",
            "python",
            "-m",
            "evaluation.gso_zero123plus.prepare",
        ],
        [
            ROOT / "tianyi/models/zero123plus_v11/run.sh",
            "--requests",
            "/outputs/requests.jsonl",
        ],
        [
            launcher,
            "a100-cu124-huggingnft",
            "python",
            "-m",
            "evaluation.gso_zero123plus.score",
        ],
    ]
    for command in commands:
        subprocess.run(command, env=env, check=True)


if __name__ == "__main__":
    main()
