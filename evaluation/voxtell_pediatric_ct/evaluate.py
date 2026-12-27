"""Run the single-case Pediatric-CT-SEG liver and right kidney evaluation."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main(
    *,
    model=ROOT / "tianyi/models/voxtell/run.sh",
    cpu=(ROOT / "scripts/run_a100.sh", "a100-cu124-voxtell-cpu", "python", "-m"),
    output=Path("outputs/voxtell_pediatric_ct"),
):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=output)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    subprocess.run(
        [*cpu, "evaluation.voxtell_pediatric_ct.prepare"], env=env, check=True
    )
    if not args.score_only:
        subprocess.run(
            [
                model,
                "--input",
                "/outputs/case/ct.nii.gz",
                "--output-dir",
                "/outputs/predictions",
                "--labels",
                "liver",
                "right kidney",
                "--seed",
                "42",
            ],
            env=env,
            check=True,
        )
    subprocess.run([*cpu, "evaluation.voxtell_pediatric_ct.score"], env=env, check=True)


if __name__ == "__main__":
    main()
