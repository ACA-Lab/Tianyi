"""Generate, render and score the frozen HY-Motion SSAE subset on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/hy_motion_1_0/ssae-muxic500"
    )
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    runtime = "/opt/tianyi/hy-motion:/opt/tianyi/hy-motion/deps"
    for stage, pythonpath in (
        (
            "generate",
            f"{runtime}:/opt/tianyi/hy-motion/infer:/opt/tianyi/transformers-5.8",
        ),
        ("score", f"{runtime}:/opt/tianyi/transformers-4.51"),
    ):
        subprocess.run(
            [
                ROOT / "scripts/run_muxic500.sh",
                "-m",
                f"evaluation.hy_motion_ssae._{stage}_MUXIC500",
                "--output-dir",
                "/outputs",
            ],
            env={
                **os.environ,
                "TIANYI_OUTPUT_DIR": str(output),
                "TIANYI_MUXI_OMP_NUM_THREADS": "8",
                "TIANYI_MUXI_PYTHONPATH": pythonpath,
            },
            check=True,
        )


if __name__ == "__main__":
    main()
