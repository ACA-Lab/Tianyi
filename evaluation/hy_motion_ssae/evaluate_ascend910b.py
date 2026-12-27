"""Generate HY-Motion clips and score the 324 SSAE questions on Ascend 910B."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["hy_motion_1_0"])
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "ssae"
    for stage, pythonpath in (
        ("generate", "/opt/tianyi/hy-motion:/opt/sdxs"),
        ("score", "/opt/sd15"),
    ):
        subprocess.run(
            [
                "bash",
                ROOT / "scripts/run_ascend910b.sh",
                "-m",
                "evaluation.hy_motion_ssae.run_ascend910b",
                stage,
                "--output-dir",
                "/outputs",
            ],
            env={
                **os.environ,
                "TIANYI_OUTPUT_DIR": str(output.resolve()),
                "TIANYI_ASCEND_PYTHONPATH": pythonpath,
            },
            check=True,
        )


if __name__ == "__main__":
    main()
