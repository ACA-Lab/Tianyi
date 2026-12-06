"""Generate and score the frozen LongVie2 MOVi-A benchmark clips."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "scripts/run_a100.sh"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/longvie2/movi_a"
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()

    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    if not args.score_only:
        subprocess.run(
            [
                RUN,
                "a100-cu124-longvie2",
                "python",
                "-m",
                "evaluation.movi_longvie2.prepare",
                "--output",
                "/outputs",
            ],
            check=True,
            env=env,
        )
        subprocess.run(
            [
                ROOT / "tianyi/models/longvie2/run.sh",
                "--requests",
                "/outputs/requests.json",
                "--steps",
                "20",
            ],
            check=True,
            env=env,
        )
    subprocess.run(
        [
            RUN,
            "a100-cu124-py310-ffmpeg44-cpu",
            "python",
            "-m",
            "evaluation.movi_longvie2.score",
            "--references",
            "/outputs/inputs",
            "--generated",
            "/outputs/generated",
            "--output",
            "/outputs/scoring",
        ],
        check=True,
        env=env,
    )


if __name__ == "__main__":
    main()
