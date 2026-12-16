"""Score Asset Harvester on the three held-out NVIDIA AV views on C500."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.asset_harvester_av.evaluate import ROOT, SAMPLE, download_views


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/asset_harvester_av_muxic500")
    )
    args = parser.parse_args()
    output = args.output_dir.resolve()
    download_views(output / "data")
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    subprocess.run(
        [
            ROOT / "tianyi/platforms/MUXI_C500/asset_harvester/run.sh",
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
    env.pop("PYTORCH_ENABLE_SAME_RAND_A100", None)
    env["TIANYI_MUXI_PYTHONPATH"] = (
        "/opt/tianyi/asset-harvester:/opt/tianyi/asset-harvester/deps"
    )
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "-m",
            "evaluation.asset_harvester_av.score",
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
