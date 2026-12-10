"""Generate and score the 15 Vista Virtual KITTI 2 sequences on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.vkitti2_future.evaluate import ROOT, prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/vista/vkitti2-c500"
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    prepare(output)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    if not args.score_only:
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MUXI_C500/vista/run.sh",
                "--requests",
                "/outputs/requests.json",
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
            "evaluation.vkitti2_future.score",
        ],
        env={**env, "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/clean-fid"},
        check=True,
    )


if __name__ == "__main__":
    main()
