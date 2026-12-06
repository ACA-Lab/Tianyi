"""Restore and score 100 paired DIV2K crops on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("seedvr2_3b",))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "div2k-seedvr-mlu590"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    launcher = ROOT / "scripts/run_mlu590.sh"
    subprocess.run(
        [
            launcher,
            "--seedvr2-native",
            "-m",
            "torch.distributed.run",
            "--master-addr=127.0.0.1",
            "--nproc-per-node=1",
            "-m",
            "evaluation.div2k_seedvr._generate_MLU590",
            "--model",
            args.model,
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [launcher, "--div2k-dat-score", "-m", "evaluation.div2k_seedvr.score"],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
