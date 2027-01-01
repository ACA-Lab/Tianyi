"""Score five SceneDreamer landscapes on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

if __package__:
    from .evaluate import ROOT, SEEDS, prepare, render_args
else:
    from evaluate import ROOT, SEEDS, prepare, render_args


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="scenedreamer", choices=("scenedreamer",))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs/scenedreamer/commons_kid_mlu590",
    )
    parser.add_argument("--terrain-dir", type=Path)
    parser.add_argument("--latent-dir", type=Path)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    prepare(output / "reference")
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    if not args.score_only:
        for seed in SEEDS:
            subprocess.run(
                [
                    ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh",
                    *render_args(output, seed, args.terrain_dir, args.latent_dir),
                ],
                check=True,
                env=env,
            )
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--scenedreamer-score",
            "-m",
            "evaluation.scenedreamer_kid.score_MLU590",
        ],
        check=True,
        env=env,
    )


if __name__ == "__main__":
    main()
