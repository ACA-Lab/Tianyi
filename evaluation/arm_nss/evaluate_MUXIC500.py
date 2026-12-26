"""Evaluate Arm NSS on the official 100-frame sequence on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.arm_nss.evaluate import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/arm_nss/test-muxic500"
    )
    args = parser.parse_args()
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    env.pop("PYTORCH_ENABLE_SAME_RAND_A100", None)
    env["TIANYI_MUXI_PYTHONPATH"] = "/opt/tianyi/arm-nss:/opt/tianyi/fivebench"
    subprocess.run(
        [ROOT / "scripts/run_muxic500.sh", "-m", "evaluation.arm_nss.score"],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
