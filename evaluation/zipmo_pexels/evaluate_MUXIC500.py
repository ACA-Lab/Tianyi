"""Evaluate the fixed ten-clip ZipMo Pexels subset on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/zipmo_pexels_muxic500")
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve()),
        "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/zipmo:/opt/tianyi/zipmo/deps:/opt/tianyi/comfyui",
    }
    cpu = [ROOT / "scripts/run_muxic500.sh", "--cpu", "-m"]
    if not args.score_only:
        subprocess.run([*cpu, "evaluation.zipmo_pexels.prepare"], env=env, check=True)
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MUXI_C500/zipmo_sparse/run.sh",
                "--video-dir",
                "/outputs/dataset/pexels",
                "--tracks",
                "/outputs/dataset/tracks.pt",
                "--output",
                "/outputs/results.pt",
            ],
            env=env,
            check=True,
        )
    subprocess.run(
        [
            *cpu,
            "evaluation.zipmo_pexels.score",
            "/outputs/results.pt",
            "/outputs/metrics.json",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
