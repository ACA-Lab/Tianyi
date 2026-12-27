"""Evaluate the official 100-frame Arm NSS sequence on Ascend 910B."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/arm_nss/ascend910b"
    )
    args = parser.parse_args()
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve()),
        "TIANYI_ASCEND_PYTHONPATH": "/opt/tianyi/arm-nss",
    }
    subprocess.run(
        [
            "bash",
            ROOT / "scripts/run_ascend910b.sh",
            "-c",
            "from pathlib import Path; "
            "from tianyi.platforms.Ascend_910B.device import use_fp32; "
            "from evaluation.arm_nss.score import score; "
            "use_fp32(); score(Path('/outputs'), device='npu:0')",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
