"""Generate and score the LaikaDream dataset on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.laikadream_distribution.evaluate import ROOT, archived_crop_args


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archived-crop", type=Path)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/laikadream_v1_muxic500")
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    crop_args = archived_crop_args(args.archived_crop, output)
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(output),
        "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/wam:/opt/tianyi/clean-fid",
    }
    if not args.score_only:
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MUXI_C500/laikadream_v1/run.sh",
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
            ROOT / "scripts/run_muxic500.sh",
            "--cpu",
            "-m",
            "evaluation.laikadream_distribution.score",
            *crop_args,
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
