"""Generate and score the Serega distribution evaluation on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.serega_distribution.evaluate import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/serega_distribution/muxic500"
    )
    parser.add_argument("--checkpoint", help="Checkpoint path inside the container")
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve()),
    }
    if not args.score_only:
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MUXI_C500/serega_image_1_mini/run.sh",
                "--seed",
                "42",
                "--count",
                "100",
                "--output-dir",
                "/outputs/generated",
                *(["--checkpoint", args.checkpoint] if args.checkpoint else []),
            ],
            env=env,
            check=True,
        )
    env["TIANYI_MUXI_PYTHONPATH"] = (
        "/opt/tianyi/wam:/opt/tianyi/clean-fid:/opt/tianyi/humo/deps"
    )
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "--cpu",
            "--bash",
            "-c",
            "OPENBLAS_NUM_THREADS=4 exec python3 -m evaluation.serega_distribution.score",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
