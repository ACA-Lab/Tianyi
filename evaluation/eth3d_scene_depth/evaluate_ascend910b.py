"""Evaluate multi-view depth on the 15 ETH3D views with Ascend 910B."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCES = {
    "dvlt": "dvlt/src",
    "vgg_ttt": "vgg-ttt",
    "hunyuanworld_mirror": "worldmirror",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=SOURCES)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "eth3d-ascend910b"
    source = SOURCES[args.model]
    if args.model == "dvlt":
        command = ["-m", "evaluation.eth3d_scene_depth.score"]
    else:
        command = [
            "-c",
            "from evaluation.eth3d_scene_depth.score import main; "
            f"from tianyi.platforms.Ascend_910B.{args.model}.infer import load_model; "
            "main(load_model)",
        ]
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
