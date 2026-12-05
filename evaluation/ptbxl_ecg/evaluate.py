"""Generate and score the 100-case PTB-XL test-fold reference protocol."""

import argparse
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
COUNT = 100


def generate_set(env):
    devices = env.get("GPU_ID", "0").split(",")
    size, remainder = divmod(COUNT, len(devices))
    start = 0
    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        jobs = []
        for index, device in enumerate(devices):
            count = size + (index < remainder)
            jobs.append(
                pool.submit(
                    subprocess.run,
                    [
                        ROOT / "tianyi/models/deepfake_ecg/run.sh",
                        "--start",
                        str(start),
                        "--count",
                        str(count),
                        "--output-dir",
                        "/outputs/generated",
                    ],
                    check=True,
                    env={**env, "GPU_ID": device},
                )
            )
            start += count
        for job in jobs:
            job.result()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/ptbxl_ecg"))
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    if not args.score_only:
        generate_set(env)
    subprocess.run(
        [
            ROOT / "scripts/run_a100.sh",
            "a100-cu124-py310-cpu",
            "python",
            "-m",
            "evaluation.ptbxl_ecg.score",
        ],
        check=True,
        env=env,
    )


if __name__ == "__main__":
    main()
