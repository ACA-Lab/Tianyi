"""Restore and score the full REDS validation split on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.reds_swiftvr.evaluate import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/swiftvr/reds-muxic500"
    )
    args = parser.parse_args()
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    cpu = [ROOT / "scripts/run_muxic500.sh", "--cpu", "-m"]
    subprocess.run([*cpu, "evaluation.reds_swiftvr.prepare"], check=True, env=env)
    subprocess.run(
        [
            ROOT / "tianyi/platforms/MUXI_C500/swiftvr/run.sh",
            "--requests",
            "/outputs/requests.jsonl",
        ],
        check=True,
        env=env,
    )
    subprocess.run(
        [*cpu, "evaluation.reds_swiftvr.score"],
        check=True,
        env={
            **env,
            "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/swiftvr/deps:/opt/tianyi/clean-fid",
        },
    )


if __name__ == "__main__":
    main()
