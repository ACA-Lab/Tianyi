"""Generate and score OmniDreams videos for the frozen 15 CMHT driving windows."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/omnidreams/cmht15")
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Stop after rendering the CMHT inputs.",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    launcher = ROOT / "scripts/run_a100.sh"
    inference = ROOT / "tianyi/models/omnidreams/run.sh"
    subprocess.run(
        [
            launcher,
            "a100-cu124-omnidreams",
            "python",
            "-m",
            "evaluation.cmht_omnidreams._dataset",
        ],
        env=env,
        check=True,
    )
    if args.prepare_only:
        return
    subprocess.run(
        [inference, "--requests", "/outputs/requests.jsonl"], env=env, check=True
    )
    subprocess.run(
        [
            launcher,
            "a100-cu117-vbench",
            "python",
            "-m",
            "evaluation.cmht_omnidreams._score",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
