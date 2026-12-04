"""Run the 15 archived X-Dance pairs and score nine VBench-I2V dimensions."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/steadydancer_xdance")
    )
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    runner = ROOT / "scripts/run_a100.sh"
    subprocess.run(
        [
            runner,
            "a100-cu117-vbench-cpu",
            "python",
            "-m",
            "evaluation.steadydancer_xdance.protocol",
            "prepare",
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            ROOT / "tianyi/models/steadydancer_gguf/run.sh",
            "--requests",
            "/outputs/requests.jsonl",
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            runner,
            "a100-cu117-vbench",
            "python",
            "-m",
            "evaluation.steadydancer_xdance.protocol",
            "score",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
