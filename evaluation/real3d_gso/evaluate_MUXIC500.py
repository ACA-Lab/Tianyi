"""Evaluate Real3D on Google Scanned Objects on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATHS = (
    "/opt/tianyi/real3d:/opt/tianyi/openlrm/deps:/opt/tianyi/clean-fid:"
    "/opt/tianyi/transformers-4.57:/opt/tianyi/lucidfusion/deps"
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("real3d",))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "real3d_gso"
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "-m",
            "evaluation.real3d_gso.evaluate",
            "--output-dir",
            "/outputs",
            *(["--score-only"] if args.score_only else []),
        ],
        env={
            **os.environ,
            "TIANYI_OUTPUT_DIR": str(output.resolve()),
            "TIANYI_MUXI_PYTHONPATH": MODEL_PATHS,
        },
        check=True,
    )


if __name__ == "__main__":
    main()
