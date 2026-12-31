"""Replay both variants of the DAVIS spatial-upscale diagnostic."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main(*, ascend=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/ltx23_pixel_upscaler/davis"
    )
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    if ascend:
        env["TIANYI_ASCEND_PYTHONPATH"] = "/opt/comfy:/opt/wan"
        launch = [ROOT / "scripts/run_ascend910b.sh", "-m"]
        models = ROOT / "tianyi/platforms/Ascend_910B"
    else:
        launch = [
            ROOT / "scripts/run_a100.sh",
            "a100-cu124-davis-restoration",
            "python",
            "-m",
        ]
        models = ROOT / "tianyi/models"
    subprocess.run(
        [*launch, "evaluation.davis_pixel_upscaler.prepare"], check=True, env=env
    )
    for scale in (2, 4):
        subprocess.run(
            [
                models / "ltx23_pixel_upscaler/run.sh",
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
