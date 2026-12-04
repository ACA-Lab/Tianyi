"""Generate and score the three DAVIS-2017 clips used for UniAnimate-DiT."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/unianimate_davis")
    )
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    evaluate = [
        ROOT / "scripts/run_a100.sh",
        "a100-cu124-unianimate-cpu",
        "python",
        "-m",
        "evaluation.unianimate_davis.protocol",
    ]
    subprocess.run([*evaluate, "prepare"], env=env, check=True)
    subprocess.run(
        [
            ROOT / "tianyi/models/unianimate_dit/run.sh",
            "--requests",
            "/outputs/requests.jsonl",
        ],
        env=env,
        check=True,
    )
    subprocess.run([*evaluate, "score"], env=env, check=True)


if __name__ == "__main__":
    main()
