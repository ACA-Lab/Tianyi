"""Generate four 25-image AiM shards and score them against ImageNetV2."""

import argparse
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--gpus", nargs=4, default=["0", "1", "2", "3"])
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    destination = (
        args.output_dir or ROOT / "outputs" / args.model / "imagenetv2_kid"
    ).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(destination)}
    launcher = ROOT / "tianyi" / "models" / args.model / "run.sh"

    def generate(shard):
        subprocess.run(
            [
                launcher,
                "--seed",
                str(42 + 25 * shard),
                "--count",
                "25",
                "--output-dir",
                f"/outputs/generated/{shard}",
            ],
            env={**env, "GPU_ID": args.gpus[shard]},
            check=True,
        )

    with ThreadPoolExecutor(max_workers=4) as workers:
        list(workers.map(generate, range(4)))
    subprocess.run(
        [
            ROOT / "scripts/run_a100.sh",
            "a100-cu124-py310",
            "python",
            "-m",
            "evaluation.imagenetv2_kid.score",
        ],
        env={**env, "GPU_ID": args.gpus[0]},
        check=True,
    )


if __name__ == "__main__":
    main()
