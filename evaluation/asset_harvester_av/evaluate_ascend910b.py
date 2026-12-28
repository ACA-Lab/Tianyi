"""Score Asset Harvester on the three held-out NVIDIA AV views."""

import argparse
from pathlib import Path

from evaluation.asset_harvester_av.evaluate import ROOT, evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/asset_harvester_av_ascend910b")
    )
    args = parser.parse_args()
    evaluate(
        args.output_dir.resolve(),
        ROOT / "tianyi/platforms/Ascend_910B/asset_harvester/run.sh",
        [
            ROOT / "scripts/run_ascend910b.sh",
            "-m",
            "evaluation.asset_harvester_av.score",
            "--device",
            "cpu",
        ],
        env={
            "TIANYI_ASCEND_PYTHONPATH": "/workspace:/opt/tianyi/asset-harvester:/opt/sd1:/opt/wan"
        },
    )


if __name__ == "__main__":
    main()
