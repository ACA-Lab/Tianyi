"""Score ArtGAN paintings against the frozen NGA subset on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("artgan",), required=True)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/artgan/nga-mlu590")
    )
    args = parser.parse_args()
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    subprocess.run(
        [
            ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh",
            "--seed",
            "42",
            "--count",
            "10000",
            "--output-dir",
            "/outputs/generated",
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--pool3-fid",
            "-m",
            "evaluation.nga_artgan._score_MLU590",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
