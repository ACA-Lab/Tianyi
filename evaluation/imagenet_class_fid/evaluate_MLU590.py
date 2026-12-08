"""Evaluate 100 ImageNet classes generated on MLU590."""

import argparse
import json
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
            "mar_base",
            "pixeldit_xl_imagenet256",
            "rit_xl",
            "sit_redi_xl2",
            "sit_xl_internal_guidance",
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
    config = ROOT / "tianyi/models" / args.model / "config.json"
    options = json.loads(config.read_text()) if config.is_file() else {}
    batch_size = options.get("imagenet_class_fid", {}).get("batch_size", 32)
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
        [
            launcher,
            "--clean-fid-cpu",
            "-m",
            "evaluation.imagenet_class_fid.score",
            "--batch-size",
            str(batch_size),
        ],
        check=True,
        env=env,
    )


if __name__ == "__main__":
    main()
