"""Run SoulX-FlashHead on 15 TalkVid test clips and report SyncNet confidence."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/soulx_flashhead")
    )
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    launcher = ROOT / "scripts/run_a100.sh"
    model = ROOT / "tianyi/models/soulx_flashhead/run.sh"
    for command in (
        [
            launcher,
            "a100-cu124-py310-cpu",
            "python",
            "-m",
            "evaluation.talkvid_syncnet._dataset",
        ],
        [model, "--requests", "/outputs/requests.jsonl"],
        [
            launcher,
            "a100-cu124-syncnet-cpu",
            "python",
            "-m",
            "evaluation.talkvid_syncnet._score",
        ],
    ):
        subprocess.run(command, env=env, check=True)


if __name__ == "__main__":
    main()
