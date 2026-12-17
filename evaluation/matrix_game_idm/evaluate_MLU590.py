"""Evaluate Matrix-Game keyboard and camera controls on 15 clips."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["matrix_game"], required=True)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/MLU_590/matrix_game/idm"
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()

    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    evaluate = [
        ROOT / "scripts/run_mlu590.sh",
        "--matrix-game-eval",
        "-m",
        "evaluation.matrix_game_idm.evaluate",
        "--work-dir",
        "/outputs",
    ]
    if not args.score_only:
        subprocess.run([*evaluate, "--prepare"], env=env, check=True)
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MLU_590/matrix_game/run.sh",
                "--jobs",
                "/outputs/jobs.json",
            ],
            env=env,
            check=True,
        )
    subprocess.run(evaluate, env=env, check=True)


if __name__ == "__main__":
    main()
