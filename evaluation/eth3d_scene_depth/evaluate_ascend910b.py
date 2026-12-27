"""Evaluate multi-view depth on the 15 ETH3D views with Ascend 910B."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["dvlt", "vgg_ttt"])
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "eth3d-ascend910b"
    if args.model == "vgg_ttt":
        source = "vgg-ttt"
        command = [
            "-c",
            "from evaluation.eth3d_scene_depth.score import main; "
            "from tianyi.platforms.Ascend_910B.vgg_ttt.infer import load_model; "
            "main(load_model)",
        ]
    else:
        source = "dvlt/src"
        command = ["-m", "evaluation.eth3d_scene_depth.score"]
    subprocess.run(
        [
            ROOT / "scripts/run_ascend910b.sh",
            *command,
            "--model",
            args.model,
            "--output-dir",
            "/outputs",
        ],
        env={
            **os.environ,
            "TIANYI_OUTPUT_DIR": str(output.resolve()),
            "TIANYI_ASCEND_PYTHONPATH": f"/opt/eth3d:/opt/tianyi/{source}",
        },
        check=True,
    )


if __name__ == "__main__":
    main()
