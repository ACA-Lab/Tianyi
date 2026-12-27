"""Evaluate WaLa-SV-1B on five Google Scanned Objects using Ascend 910B."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/gso_wala")
    args = parser.parse_args()
    subprocess.run(
        [
            "bash",
            ROOT / "scripts/run_ascend910b.sh",
            "-m",
            "evaluation.gso_wala.evaluate",
            "--output-dir",
            "/outputs",
        ],
        env={
            **os.environ,
            "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve()),
            "TIANYI_ASCEND_PYTHONPATH": "/opt/tianyi/wala",
        },
        check=True,
    )


if __name__ == "__main__":
    main()
