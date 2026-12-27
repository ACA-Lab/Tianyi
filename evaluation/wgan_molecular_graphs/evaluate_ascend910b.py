"""Evaluate the WGAN molecular graph SavedModel on Ascend 910B."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs/wgan_molecular_graphs/ascend910b",
    )
    args = parser.parse_args()
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve()),
        "TIANYI_ASCEND_PYTHONPATH": "/opt/maxim",
    }
    subprocess.run(
        [
            ROOT / "scripts/run_ascend910b.sh",
            "-c",
            "from evaluation.wgan_molecular_graphs.evaluate import main; "
            "from tianyi.platforms.Ascend_910B.wgan_molecular_graphs.infer import generate; "
            "main(generate)",
            "--output-dir",
            "/outputs",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
