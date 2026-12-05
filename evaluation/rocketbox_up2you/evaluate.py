"""Run UP2You and score the complete eight-avatar Rocketbox subset."""

import argparse
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from evaluation.rocketbox_up2you.protocol import SAMPLES

ROOT = Path(__file__).resolve().parents[2]


def generate_subset(devices, env):
    def worker(index, device):
        for identity, _ in SAMPLES[index :: len(devices)]:
            subprocess.run(
                [
                    ROOT / "tianyi/models/up2you/run.sh",
                    "--input-dir",
                    f"/outputs/views/{identity}",
                    "--output-dir",
                    f"/outputs/generated/{identity}",
                ],
                env={**env, "GPU_ID": device},
                check=True,
            )

    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        jobs = [pool.submit(worker, i, device) for i, device in enumerate(devices)]
        for job in jobs:
            job.result()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/rocketbox_up2you")
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    launcher = [ROOT / "scripts/run_a100.sh", "a100-cu124-up2you-cpu", "python", "-m"]
    prepare = [*launcher, "evaluation.rocketbox_up2you.prepare"]
    if args.score_only:
        prepare.append("--mesh-only")
    subprocess.run(prepare, env=env, check=True)
    if not args.score_only:
        generate_subset(env.get("GPU_ID", "0").split(","), env)
    subprocess.run(
        [*launcher, "evaluation.rocketbox_up2you.score"], env=env, check=True
    )


if __name__ == "__main__":
    main()
