"""Run the SpatialGen layout PSNR evaluation on MetaX C500."""

import argparse
from pathlib import Path

from evaluation.spatialgen_layout.evaluate import ROOT, evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs/flux_1_layout_controlnet_c500",
    )
    evaluate(
        parser.parse_args().output_dir,
        model=ROOT / "tianyi/platforms/MUXI_C500/flux_1_layout_controlnet",
        runner=[ROOT / "scripts/run_muxic500.sh", "--cpu"],
    )


if __name__ == "__main__":
    main()
