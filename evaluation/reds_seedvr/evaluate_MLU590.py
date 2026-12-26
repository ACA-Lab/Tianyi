"""Evaluate the SeedVR2 7B standard checkpoint on REDS sequence 027 on MLU590."""

import argparse
import os
import subprocess
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONTAINER = ROOT / "scripts/run_mlu590.sh"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("seedvr2_7b",), required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "reds-mlu590"
    run = partial(
        subprocess.run,
        env={**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())},
        check=True,
    )
    run(
        [
            CONTAINER,
            "--seedvr2-native",
            "-m",
            "torch.distributed.run",
            "--master-addr=127.0.0.1",
            "--master-port=29500",
            "--nproc-per-node=1",
            "-m",
            "evaluation.reds_seedvr.generate",
            "--variant",
            "standard",
            "--model-package",
            "tianyi.platforms.MLU_590",
        ]
    )
    run(
        [
            CONTAINER,
            "--cpu-image-metrics",
            "-m",
            "evaluation.reds_seedvr.score",
            "--variant",
            "standard",
        ]
    )


if __name__ == "__main__":
    main()
