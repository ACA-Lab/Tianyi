"""Evaluate 4× DAT reconstruction on the DIV2K validation set."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", required=True, choices=("nomos8k_dat_x4", "realwebphoto_dat2_x4")
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "div2k-dat-ascend910b"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    run = ["bash", ROOT / "scripts/run_ascend910b.sh", "-m"]
    subprocess.run(
        [
            *run,
            "evaluation.div2k_dat.generate",
            "--platform",
            "ascend910b",
            "--model",
            args.model,
        ],
        env=env,
        check=True,
    )
    subprocess.run([*run, "evaluation.div2k_dat.score"], env=env, check=True)


if __name__ == "__main__":
    main()
