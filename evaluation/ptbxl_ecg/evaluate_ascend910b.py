"""Run the fixed PTB-XL waveform evaluation on Ascend 910B."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.ptbxl_ecg.evaluate import COUNT

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/ptbxl_ecg_ascend910b")
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    if not args.score_only:
        subprocess.run(
            [
                ROOT / "tianyi/platforms/Ascend_910B/deepfake_ecg/run.sh",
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
            "bash",
            ROOT / "scripts/run_ascend910b.sh",
            "--bash",
            "-c",
            "OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=2 "
            "exec python -m evaluation.ptbxl_ecg.score",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
