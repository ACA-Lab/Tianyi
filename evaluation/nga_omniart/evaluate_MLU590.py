"""Generate and score 100 OmniArt images on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("stylegan2_omniart",), required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    base = args.output_dir or Path("outputs") / args.model
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str((base / "nga-omniart-mlu590").resolve()),
    }
    runner = ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh"
    subprocess.run(
        [runner, "--count", "100", "--output-dir", "/outputs/generated"],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--pool3-fid",
            "-m",
            "evaluation.nga_omniart._score_MLU590",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
