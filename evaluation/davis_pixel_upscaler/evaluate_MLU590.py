"""Evaluate both LTX spatial upscale variants on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("ltx23_pixel_upscaler",))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs/ltx23_pixel_upscaler/davis-mlu590",
    )
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    launch = [ROOT / "scripts/run_mlu590.sh", "--ltx-restoration", "-m"]
    subprocess.run(
        [*launch, "evaluation.davis_pixel_upscaler.prepare"], check=True, env=env
    )
    for scale in (2, 4):
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MLU_590/ltx23_pixel_upscaler/run.sh",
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
