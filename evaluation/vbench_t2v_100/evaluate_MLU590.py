"""Generate 100 Zeroscope XL clips and run VBench on MLU590."""

import argparse
from pathlib import Path

from evaluate import ROOT, evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["zeroscope_v2_xl"])
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "vbench-mlu590"
    evaluate(
        output.resolve(),
        ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh",
        [
            ROOT / "scripts/run_mlu590.sh",
            "--zeroscope-xl-score",
            "-m",
            "evaluation.vbench_t2v_100.score_MLU590",
        ],
    )


if __name__ == "__main__":
    main()
