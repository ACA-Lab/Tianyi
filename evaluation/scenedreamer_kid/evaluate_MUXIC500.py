"""Evaluate SceneDreamer on the five terrain maps from an A100 run."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.scenedreamer_kid.evaluate import ROOT, SEEDS, prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--terrain-dir", type=Path, default=ROOT / "outputs/scenedreamer/commons_kid"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs/scenedreamer/commons_kid_muxic500",
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    prepare(output / "reference")
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    if not args.score_only:
        for seed in SEEDS:
            subprocess.run(
                [
                    ROOT / "tianyi/platforms/MUXI_C500/scenedreamer/run.sh",
                    "--seed",
                    str(seed),
                    "--terrain-dir",
                    "/assets",
                    "--output-dir",
                    f"/outputs/seed{seed}",
                ],
                env={
                    **env,
                    "TIANYI_ASSET_DIR": str(args.terrain_dir.resolve() / f"seed{seed}"),
                },
                check=True,
            )
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "--cpu",
            "-m",
            "evaluation.scenedreamer_kid.score_muxic500",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
