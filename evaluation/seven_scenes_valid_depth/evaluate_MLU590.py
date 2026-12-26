"""Evaluate Align3R point maps against valid Kinect depths on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("align3r_depthpro",), required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = (
        args.output_dir or ROOT / "outputs" / args.model / "seven_scenes_valid_depth"
    )
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--align3r",
            "-c",
            "from evaluation.seven_scenes_valid_depth.score import main; "
            "from tianyi.platforms.MLU_590.align3r_depthpro.infer import infer_scene; "
            "main(infer_scene)",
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
