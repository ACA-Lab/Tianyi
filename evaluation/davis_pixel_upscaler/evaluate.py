"""Replay both variants of the DAVIS spatial-upscale diagnostic."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/ltx23_pixel_upscaler/davis"
    )
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    launch = [
        ROOT / "scripts/run_a100.sh",
        "a100-cu124-davis-restoration",
        "python",
        "-m",
    ]
    subprocess.run(
        [*launch, "evaluation.davis_pixel_upscaler.prepare"], check=True, env=env
    )
    for scale in (2, 4):
        subprocess.run(
            [
                ROOT / "tianyi/models/ltx23_pixel_upscaler/run.sh",
                "--scale",
                str(scale),
                "--requests",
                f"/outputs/requests_x{scale}.jsonl",
            ],
            check=True,
            env=env,
        )
    subprocess.run(
        [*launch, "evaluation.davis_pixel_upscaler.score"], check=True, env=env
    )


if __name__ == "__main__":
    main()
