"""Evaluate calibrated GSO views on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", choices=("zero123", "stable_zero123"), default="zero123"
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / f"gso_{args.model}"
    pythonpath = "/opt/tianyi/zero123"
    if args.model == "stable_zero123":
        pythonpath = f"/opt/tianyi/stable-zero123:{pythonpath}"
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(output.resolve()),
        "TIANYI_MUXI_PYTHONPATH": pythonpath,
        "TIANYI_MUXI_OMP_NUM_THREADS": "6",
    }
    env.pop("PYTORCH_ENABLE_SAME_RAND_A100", None)
    # Keep one random stream continuous across all 40 views.
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "-m",
            "evaluation.gso_zero123.evaluate",
            "--model",
            args.model,
            "--calibrated",
            "--output-dir",
            "/outputs",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
