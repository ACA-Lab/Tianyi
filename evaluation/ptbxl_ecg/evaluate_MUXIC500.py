"""Run the fixed PTB-XL waveform evaluation on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.ptbxl_ecg.evaluate import COUNT

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/ptbxl_ecg_muxic500")
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    if not args.score_only:
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MUXI_C500/deepfake_ecg/run.sh",
                "--count",
                str(COUNT),
                "--output-dir",
                "/outputs/generated",
            ],
            env=env,
            check=True,
        )
    subprocess.run(
        [ROOT / "scripts/run_muxic500.sh", "--cpu", "-m", "evaluation.ptbxl_ecg.score"],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
