"""Run the SpatialGen layout PSNR evaluation on Ascend 910B."""

import argparse
from pathlib import Path

from evaluation.spatialgen_layout.evaluate import ROOT, evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs/flux_1_layout_controlnet_910b",
    )
    evaluate(
        parser.parse_args().output_dir,
        model=ROOT / "tianyi/platforms/Ascend_910B/flux_1_layout_controlnet",
        runner=["bash", ROOT / "scripts/run_ascend910b.sh"],
    )


if __name__ == "__main__":
    main()
