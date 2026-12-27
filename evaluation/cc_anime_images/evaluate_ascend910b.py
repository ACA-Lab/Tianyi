"""Generate and score the 100 FBAnimeGAN images on Ascend 910B."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/fbanime_gan/cc_anime_images_ascend910b"),
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    if not args.score_only:
        subprocess.run(
            [
                ROOT / "tianyi/platforms/Ascend_910B/fbanime_gan/run.sh",
                "--count",
                "100",
                "--output-dir",
                "/outputs/generated",
            ],
            env=env,
            check=True,
        )
    subprocess.run(
        [
            "bash",
            ROOT / "scripts/run_ascend910b.sh",
            "-m",
            "evaluation.cc_anime_images.evaluate",
            "--generated",
            "/outputs/generated",
            "--output",
            "/outputs/metrics.json",
            "--device",
            "cpu",
        ],
        env={**env, "TIANYI_ASCEND_PYTHONPATH": "/opt/fid"},
        check=True,
    )


if __name__ == "__main__":
    main()
