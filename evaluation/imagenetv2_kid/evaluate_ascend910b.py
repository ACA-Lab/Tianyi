"""Generate four 25-image AiM shards and score them against ImageNetV2."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    destination = (
        args.output_dir or ROOT / "outputs" / args.model / "imagenetv2-kid-ascend910b"
    ).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(destination)}
    launcher = ROOT / "tianyi" / "platforms/Ascend_910B" / args.model / "run.sh"

    for shard in range(4):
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
            env=env,
            check=True,
        )

    subprocess.run(
        [
            "bash",
            ROOT / "scripts/run_ascend910b.sh",
            "-m",
            "evaluation.imagenetv2_kid.score",
            "--device",
            "cpu",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
