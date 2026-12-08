"""Evaluate 100 ImageNet classes generated on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        choices=(
            "dip_imagenet",
            "facm_stage2",
            "rit_xl",
            "sit_redi_xl2",
            "spectral_forcing_700m",
        ),
        required=True,
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    output = (
        args.output_dir or ROOT / "outputs" / args.model / "imagenet_class_fid_mlu590"
    )
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    env.setdefault("TIANYI_CLEAN_FID_THREADS", "4")
    launcher = ROOT / "scripts/run_mlu590.sh"
    runner = ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh"
    subprocess.run(
        [
            runner,
            "--class-labels",
            *map(str, range(0, 1000, 10)),
            "--seed",
            "42",
            "--output-dir",
            "/outputs/generated",
        ],
        check=True,
        env=env,
    )
    subprocess.run(
        [
            launcher,
            "--clean-fid-parquet",
            "-m",
            "evaluation.imagenet_class_fid.reference",
        ],
        check=True,
        env=env,
    )
    subprocess.run(
        [launcher, "--clean-fid-cpu", "-m", "evaluation.imagenet_class_fid.score"],
        check=True,
        env=env,
    )


if __name__ == "__main__":
    main()
