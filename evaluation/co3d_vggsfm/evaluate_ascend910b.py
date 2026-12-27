"""Evaluate VGGSfM on the 50 CO3D scenes."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["vggsfm"])
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/vggsfm/CO3D-ascend910b"
    )
    args = parser.parse_args()
    subprocess.run(
        [
            "bash",
            ROOT / "scripts/run_ascend910b.sh",
            "-c",
            "from tianyi.platforms.Ascend_910B.vggsfm.infer import configure; "
            "from evaluation.co3d_vggsfm.score import main; configure(); main()",
            "--model",
            args.model,
            "--output-dir",
            "/outputs",
        ],
        env={
            **os.environ,
            "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve()),
            "TIANYI_ASCEND_PYTHONPATH": "/opt/tianyi/vggsfm:/opt/tianyi/vggsfm/deps:/opt/parquet19:/opt/sd15:/opt/tianyi/wam",
        },
        check=True,
    )


if __name__ == "__main__":
    main()
