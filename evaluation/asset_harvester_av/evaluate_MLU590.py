"""Evaluate Asset Harvester on the NVIDIA AV example with MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

from _dataset import SAMPLE, download_views

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("asset_harvester",), required=True)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/asset_harvester_av")
    )
    args = parser.parse_args()
    output = args.output_dir.resolve()
    download_views(output / "data")
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    subprocess.run(
        [
            ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh",
            "--data-root",
            "/outputs/data",
            "--output-dir",
            "/outputs/generated",
            "--num-steps",
            "10",
            "--seed",
            "42",
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--asset-harvester",
            "-m",
            "evaluation.asset_harvester_av.score_MLU590",
            "--ply",
            f"/outputs/generated/{SAMPLE}/gaussians.ply",
            "--reference",
            f"/outputs/data/{SAMPLE}/reserved_views",
            "--output-dir",
            "/outputs",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
