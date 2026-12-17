"""Run DreamMat on the 30 GSO objects and rank each against 120 reference views."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["dreammat"], required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs/MLU_590/dreammat/gso_dreammat",
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    runner = ROOT / "scripts/run_mlu590.sh"
    if not args.score_only:
        subprocess.run(
            [runner, "--dreammat", "-m", "evaluation.gso_dreammat.generate_MLU590"],
            check=True,
            env=env,
        )
    subprocess.run(
        [runner, "--ominicontrol-eval", "-m", "evaluation.gso_dreammat.score_MLU590"],
        check=True,
        env=env,
    )


if __name__ == "__main__":
    main()
