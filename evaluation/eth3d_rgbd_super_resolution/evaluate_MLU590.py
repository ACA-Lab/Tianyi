"""Evaluate LDM3D-SR on the 15 ETH3D views with MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("ldm3d_sr",))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or Path("outputs") / args.model / "eth3d-mlu590"
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--ldm3d-sr",
            "-c",
            "from evaluation.eth3d_rgbd_super_resolution.score import main; "
            "from tianyi.platforms.MLU_590.ldm3d_sr.infer import load_model; "
            "main(load_model)",
            "--model",
            args.model,
            "--output-dir",
            "/outputs",
        ],
        env={**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())},
        check=True,
    )


if __name__ == "__main__":
    main()
