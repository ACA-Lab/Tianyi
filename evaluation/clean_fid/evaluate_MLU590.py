"""Generate images on MLU590 and compare them with their Clean-FID reference set."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", required=True, choices=("latent_32_ga8", "ddpm_anime_faces_64")
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    model = Path("tianyi/platforms/MLU_590") / args.model
    output = args.output_dir or Path("outputs") / args.model / "clean_fid_mlu590"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    subprocess.run(
        [
            ROOT / model / "run.sh",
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
            "--clean-fid",
            "-m",
            "evaluation.clean_fid._score_MLU590",
            model / "config.json",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
