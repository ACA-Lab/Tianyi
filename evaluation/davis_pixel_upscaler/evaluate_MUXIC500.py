"""Run the DAVIS pixel upscaling diagnostic at both scales on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.text_benchmark import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs/ltx23_pixel_upscaler/davis_muxic500",
    )
    args = parser.parse_args()
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve()),
        "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/av-17.1:/opt/tianyi/davis-pose/deps",
    }
    cpu = [
        ROOT / "scripts/run_muxic500.sh",
        "--cpu",
        "--bash",
        "-c",
        'export PATH="/opt/tianyi/ffmpeg44/bin:$PATH"\nexec python3 -B -m "$1"',
        "davis",
    ]
    subprocess.run(
        [*cpu, "evaluation.davis_pixel_upscaler.prepare"], env=env, check=True
    )
    for scale in (2, 4):
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MUXI_C500/ltx23_pixel_upscaler/run.sh",
                "--scale",
                str(scale),
                "--requests",
                f"/outputs/requests_x{scale}.jsonl",
            ],
            env=env,
            check=True,
        )
    subprocess.run([*cpu, "evaluation.davis_pixel_upscaler.score"], env=env, check=True)


if __name__ == "__main__":
    main()
