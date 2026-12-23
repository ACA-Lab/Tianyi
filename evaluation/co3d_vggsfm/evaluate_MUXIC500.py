"""Evaluate MetaX C500 VGGSfM on the 50 CO3D pose scenes."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["vggsfm"])
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/vggsfm_muxic500"
    )
    args = parser.parse_args()
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve()),
        "TIANYI_MUXI_OMP_NUM_THREADS": "8",
        "TIANYI_MUXI_PYTHONPATH": (
            "/opt/tianyi/vggsfm:/opt/tianyi/vggsfm/deps:/opt/tianyi/benchmark-data"
            ":/opt/tianyi/hairfastgan/deps"
        ),
    }
    env.pop("PYTORCH_ENABLE_SAME_RAND_A100", None)
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "--bash",
            "-c",
            "XFORMERS_DISABLED=1 OPENBLAS_NUM_THREADS=8 exec python3 -B -m "
            f"evaluation.co3d_vggsfm.score --model {args.model} --output-dir /outputs",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
