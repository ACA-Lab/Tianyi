"""Generate and score 100 DAVIS colorization windows on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.davis_colorizer.evaluate import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs/ltx23_colorizer/davis-muxic500",
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    launcher = ROOT / "scripts/run_muxic500.sh"
    if not args.score_only:
        subprocess.run(
            [launcher, "--cpu", "-m", "evaluation.davis_colorizer.prepare"],
            check=True,
            env=env,
        )
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MUXI_C500/ltx23_colorizer/run.sh",
                "--requests",
                "/outputs/requests.jsonl",
            ],
            check=True,
            env=env,
        )
    subprocess.run(
        [launcher, "--cpu", "-m", "evaluation.davis_colorizer.score"],
        check=True,
        env=env,
    )


if __name__ == "__main__":
    main()
