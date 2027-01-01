"""Generate 100 class-conditioned images on MLU590 and score ImageNetV2 KID."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODELS = ("aim_base", "aim_large", "aim_xlarge")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or Path("outputs") / args.model / "imagenetv2_kid_mlu590"
    reference = output / "imagenetv2_reference.npy"
    if not reference.is_file():
        raise FileNotFoundError(
            f"Copy the A100 ImageNetV2 reference_inception_features.npy to {reference}"
        )
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    subprocess.run(
        [
            ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh",
            "--seed",
            "42",
            "--count",
            "100",
            "--output-dir",
            "/outputs/generated",
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--clean-fid-cpu",
            "-m",
            "evaluation.imagenetv2_kid.score",
            "--cpu",
            "--flat",
            "--reference-features",
            f"/outputs/{reference.name}",
        ],
        env={**env, "TIANYI_CLEAN_FID_THREADS": "4"},
        check=True,
    )


if __name__ == "__main__":
    main()
