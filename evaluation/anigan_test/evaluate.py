"""Generate 1,000 DDPM images and score against all 898 AniGAN testA faces."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SHARDS = 4
SHARD_SIZE = 250


def main(*, ascend=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["fewshot_anime_face_ddpm"])
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    run = "anigan_test-ascend910b" if ascend else "anigan_test"
    output = (args.output_dir or ROOT / "outputs" / args.model / run).resolve()
    models = "tianyi/models"
    runner = [
        ROOT / "scripts/run_a100.sh",
        "a100-cu124-huggingnft",
        "env",
        "CUDA_VISIBLE_DEVICES=",
        "python",
    ]
    if ascend:
        models = "tianyi/platforms/Ascend_910B"
        runner = ["bash", ROOT / "scripts/run_ascend910b.sh"]
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    launcher = ROOT / models / args.model / "run.sh"
    for index in range(SHARDS):
        subprocess.run(
            [
                launcher,
                "--seed",
                str(42 + index * SHARD_SIZE),
                "--count",
                str(SHARD_SIZE),
                "--output-dir",
                f"/outputs/generated/{index}",
            ],
            env=env,
            check=True,
        )

    subprocess.run(
        [
            *runner,
            "-m",
            "evaluation.anigan_test.score_full",
            "--device",
            "cpu",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
