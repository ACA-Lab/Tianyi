"""Evaluate WSI Generator on CRC-VAL-HE-7K with MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
COUNT = 10000


def score():
    from evaluation.wsi_crc_fid.score import main
    from tianyi.platforms.MLU_590.precision import set_precision

    set_precision()
    main("mlu:0", kid_device="cpu")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("wsi_generator",))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "crc-fid-mlu590"
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    if not args.score_only:
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MLU_590/wsi_generator/run.sh",
                "--count",
                str(COUNT),
                "--output-dir",
                "/outputs/generated",
            ],
            env=env,
            check=True,
        )
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--wsi-generator",
            "-c",
            "from evaluation.wsi_crc_fid.evaluate_MLU590 import score; score()",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
