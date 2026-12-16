"""Evaluate Zero-1-to-3 on GSO with calibrated relative cameras on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/gso_zero123")
    output = parser.parse_args().output_dir
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(output.resolve()),
        "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/zero123",
        "TIANYI_MUXI_OMP_NUM_THREADS": "6",
    }
    env.pop("PYTORCH_ENABLE_SAME_RAND_A100", None)
    # Keep the seed-428 stream continuous across all 40 views.
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "-m",
            "evaluation.gso_zero123.evaluate",
            "--model",
            "zero123",
            "--calibrated",
            "--output-dir",
            "/outputs",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
