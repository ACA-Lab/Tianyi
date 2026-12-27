"""Evaluate ArtGAN on the frozen NGA painting set with Ascend 910B."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/artgan/nga_ascend910b")
    )
    args = parser.parse_args()
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve()),
        "TIANYI_ASCEND_PYTHONPATH": "/opt/sam:/opt/comfy-qwen",
    }
    subprocess.run(
        [
            ROOT / "tianyi/platforms/Ascend_910B/artgan/run.sh",
            "--seed",
            "42",
            "--count",
            "10000",
            "--output-dir",
            "/outputs/generated",
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            "bash",
            ROOT / "scripts/run_ascend910b.sh",
            "--bash",
            "-c",
            "TORCH_DEVICE_BACKEND_AUTOLOAD=0 exec python -m evaluation.nga_artgan._score --device cpu",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
