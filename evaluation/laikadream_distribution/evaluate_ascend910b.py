"""Generate and score the LaikaDream dataset on Ascend 910B."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.laikadream_distribution.evaluate import ROOT, archived_crop_args


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archived-crop", type=Path)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/laikadream_v1_ascend910b")
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    crop_args = archived_crop_args(args.archived_crop, output)
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(output),
    }
    if not args.score_only:
        subprocess.run(
            [
                ROOT / "tianyi/platforms/Ascend_910B/laikadream_v1/run.sh",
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
            ROOT / "scripts/run_ascend910b.sh",
            "--bash",
            "-c",
            "TORCH_DEVICE_BACKEND_AUTOLOAD=0 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 "
            'exec python -m evaluation.laikadream_distribution.score "$@"',
            "bash",
            *crop_args,
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
