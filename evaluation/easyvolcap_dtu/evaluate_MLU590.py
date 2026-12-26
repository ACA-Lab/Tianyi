"""Render and score EasyVolcap's held-out DTU view on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("easyvolcap",), required=True)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/easyvolcap_dtu")
    )
    args = parser.parse_args()
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    launcher = [ROOT / "scripts/run_mlu590.sh", "--easyvolcap", "-m"]
    subprocess.run(
        [*launcher, "evaluation.easyvolcap_dtu.fixture"], env=env, check=True
    )
    subprocess.run(
        [
            ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh",
            "--scene",
            "/outputs/scan103_target_23",
            "--output-dir",
            "/outputs/generated",
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [*launcher, "evaluation.easyvolcap_dtu.score_MLU590"], env=env, check=True
    )


if __name__ == "__main__":
    main()
