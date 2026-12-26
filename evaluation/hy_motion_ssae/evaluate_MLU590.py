"""Generate HY-Motion clips and score the 324 SSAE questions on MLU590."""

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
    output = args.output_dir or ROOT / "outputs" / args.model / "ssae-mlu590"
    for stage in ("generate", "score"):
        subprocess.run(
            [
                ROOT / "scripts/run_mlu590.sh",
                "--hy-motion",
                "-m",
                "evaluation.hy_motion_ssae.run_MLU590",
                stage,
                "--output-dir",
                "/outputs",
            ],
            env={**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())},
            check=True,
        )


if __name__ == "__main__":
    main()
