"""Generate and score the 100 FBAnimeGAN images on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/cc_anime_images")
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    if not args.score_only:
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MUXI_C500/fbanime_gan/run.sh",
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
            ROOT / "scripts/run_muxic500.sh",
            "--cpu",
            "-m",
            "evaluation.cc_anime_images.evaluate",
            "--generated",
            "/outputs/generated",
            "--output",
            "/outputs/metrics.json",
            "--device",
            "cpu",
        ],
        env={**env, "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/wikiart-metrics"},
        check=True,
    )


if __name__ == "__main__":
    main()
