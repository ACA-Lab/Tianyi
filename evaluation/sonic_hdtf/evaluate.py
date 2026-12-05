"""Generate and score the fixed 100-clip Sonic HDTF evaluation."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.sonic_hdtf.prepare import prepare

ROOT = Path(__file__).resolve().parents[2]
MODULE = "evaluation.sonic_hdtf"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/sonic_hdtf")
    parser.add_argument("--use-prepared", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if args.prepare_only:
        prepare(output, args.use_prepared)
        return
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    launch = ROOT / "scripts/run_a100.sh"
    for command in (
        [
            launch,
            "a100-cu124-sonic-prepare",
            "python",
            "-m",
            f"{MODULE}.evaluate",
            "--output-dir",
            "/outputs",
            "--prepare-only",
            *(["--use-prepared"] if args.use_prepared else []),
        ],
        [ROOT / "tianyi/models/sonic/run.sh", "--requests", "/outputs/requests.jsonl"],
        [
            launch,
            "a100-cu124-sonic-score",
            "python",
            "-m",
            f"{MODULE}.score",
            "syncnet",
        ],
        [
            launch,
            "a100-cu117-vbench-custom100",
            "python",
            "-m",
            f"{MODULE}.score",
            "smoothness",
        ],
    ):
        subprocess.run(command, env=env, check=True)


if __name__ == "__main__":
    main()
