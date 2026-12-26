"""Evaluate SV3D_p on GSO-15 using MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/sv3d_gso15"))
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve()),
        "TIANYI_MUXI_PYTHONPATH": (
            "/opt/tianyi/sv3d/deps:/opt/tianyi/triposg/deps:/opt/tianyi/hi3d/deps:"
            "/opt/tianyi/hunyuan-video15/deps"
        ),
    }
    evaluate = [
        ROOT / "scripts/run_muxic500.sh",
        "--cpu",
        "-m",
        "evaluation.sv3d_gso15.evaluate",
    ]
    if not args.score_only:
        subprocess.run(
            [*evaluate, "prepare", "--work-dir", "/outputs"], env=env, check=True
        )
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MUXI_C500/sv3d_p/run.sh",
                "--requests",
                "/outputs/requests.json",
            ],
            env=env,
            check=True,
        )
    subprocess.run([*evaluate, "score", "--work-dir", "/outputs"], env=env, check=True)


if __name__ == "__main__":
    main()
