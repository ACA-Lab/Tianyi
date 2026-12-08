"""Run the ten-video ZipMo Pexels evaluation on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("zipmo_sparse",), required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/zipmo_pexels"))
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()

    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    cpu = [ROOT / "scripts/run_mlu590.sh", "--zipmo-cpu", "-m"]
    if not args.score_only:
        subprocess.run([*cpu, "evaluation.zipmo_pexels.prepare"], check=True, env=env)
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh",
                "--video-dir",
                "/outputs/dataset/pexels",
                "--tracks",
                "/outputs/dataset/tracks.pt",
                "--output",
                "/outputs/results.pt",
            ],
            check=True,
            env=env,
        )
    subprocess.run(
        [
            *cpu,
            "evaluation.zipmo_pexels.score",
            "/outputs/results.pt",
            "/outputs/metrics.json",
        ],
        check=True,
        env=env,
    )


if __name__ == "__main__":
    main()
