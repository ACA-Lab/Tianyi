"""Evaluate multi-view depth on the 15 ETH3D views with Ascend 910B."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PYTHONPATHS = {
    "map_anything": "/opt/tianyi/mapanything:/opt/tianyi/mapanything/deps",
    "map_anything_apache": "/opt/tianyi/mapanything:/opt/tianyi/mapanything/deps",
    "map_anything_v1": "/opt/tianyi/mapanything:/opt/tianyi/mapanything/deps",
    "dvlt": "/opt/eth3d:/opt/tianyi/dvlt/src",
    "vgg_ttt": "/opt/eth3d:/opt/tianyi/vgg-ttt",
    "hunyuanworld_mirror": "/opt/eth3d:/opt/tianyi/worldmirror",
    "omnivggt": "/opt/tianyi/omnivggt",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=PYTHONPATHS)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "eth3d-ascend910b"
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
            "TIANYI_ASCEND_PYTHONPATH": PYTHONPATHS[args.model],
        },
        check=True,
    )


if __name__ == "__main__":
    main()
