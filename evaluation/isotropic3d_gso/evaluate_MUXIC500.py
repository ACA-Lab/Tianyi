"""Optimize Isotropic3D on C500 and score its GSO turntable on CPU."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.isotropic3d_gso.evaluate import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/isotropic3d_gso_muxic500")
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve()),
        "TIANYI_MUXI_IMAGE": os.getenv(
            "TIANYI_ISOTROPIC3D_IMAGE", "tianyi:isotropic3d-muxic500"
        ),
        "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/gso",
    }
    cpu = [ROOT / "scripts/run_muxic500.sh", "--cpu", "-m"]
    subprocess.run([*cpu, "evaluation.isotropic3d_gso.fixture"], env=env, check=True)
    if not args.score_only:
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MUXI_C500/isotropic3d/run.sh",
                "--image",
                "/outputs/fixture/input.png",
                "--output-dir",
                "/outputs/generated",
                "--seed",
                "42",
                "--steps",
                "1000",
                "--guidance-transition",
                "80",
            ],
            env=env,
            check=True,
        )
    subprocess.run(
        [*cpu, "evaluation.isotropic3d_gso.score_MUXIC500"], env=env, check=True
    )


if __name__ == "__main__":
    main()
