"""Run the archived four-shard CIFAR-10 generation and test-set evaluation."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SAMPLE_COUNT = 10000
SHARD_COUNT = 4


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", default=os.environ.get("GPU_ID", "0,1,2,3"))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    devices = args.gpus.split(",")
    if len(devices) != SHARD_COUNT or len(set(devices)) != SHARD_COUNT:
        parser.error("--gpus requires four distinct, comma-separated CUDA devices")
    output = (
        args.output_dir or ROOT / "outputs/energy_matching_cifar10/cifar10"
    ).resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    run_a100 = ROOT / "scripts/run_a100.sh"
    subprocess.run(
        [run_a100, "a100-cu124-energy-matching", "--build-only"], check=True, env=env
    )

    run_model = ROOT / "tianyi/models/energy_matching_cifar10/run.sh"
    shard_size = SAMPLE_COUNT // SHARD_COUNT
    jobs = [
        subprocess.Popen(
            [
                run_model,
                "--start",
                str(index * shard_size),
                "--count",
                str(shard_size),
                "--output-dir",
                "/outputs/generated",
            ],
            env={**env, "GPU_ID": device},
        )
        for index, device in enumerate(devices)
    ]
    exit_codes = [job.wait() for job in jobs]
    if any(exit_codes):
        raise SystemExit("CIFAR-10 generation failed")
    subprocess.run(
        [
            run_a100,
            "a100-cu124-huggingnft",
            "python",
            "-m",
            "evaluation.cifar10_distribution._score",
        ],
        check=True,
        env={**env, "GPU_ID": devices[0]},
    )


if __name__ == "__main__":
    main()
