"""Generate the balanced ImageNetV2-10k split and run its FID and KID evaluation."""

import argparse
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
COUNT = 10000


def run_inference(env):
    devices = env.get("GPU_ID", "0").split(",")
    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        jobs = []
        for index, device in enumerate(devices):
            start = COUNT * index // len(devices)
            stop = COUNT * (index + 1) // len(devices)
            jobs.append(
                pool.submit(
                    subprocess.run,
                    [
                        ROOT / "tianyi/models/stable_velocity/run.sh",
                        "--start",
                        str(start),
                        "--count",
                        str(stop - start),
                        "--output-dir",
                        "/outputs/generated",
                    ],
                    env={**env, "GPU_ID": device},
                    check=True,
                )
            )
        for job in jobs:
            job.result()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/stable_velocity_imagenetv2")
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    if not args.score_only:
        run_inference(env)
    subprocess.run(
        [
            ROOT / "scripts/run_a100.sh",
            "a100-cu124-stable-velocity",
            "python",
            "-m",
            "evaluation.stable_velocity_imagenetv2.score",
        ],
        env={**env, "GPU_ID": env.get("GPU_ID", "0").split(",")[0]},
        check=True,
    )


if __name__ == "__main__":
    main()
