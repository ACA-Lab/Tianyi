"""Evaluate ETH3D multi-view depth on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        required=True,
        choices=(
            "map_anything",
            "map_anything_apache",
            "map_anything_v1",
            "omnivggt",
            "vgg_ttt",
            "dvlt",
            "hunyuanworld_mirror",
        ),
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    output = (
        args.output_dir or ROOT / "outputs" / args.model / "eth3d_scene_depth_muxic500"
    )
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    if args.model in ("map_anything_v1", "omnivggt", "vgg_ttt", "hunyuanworld_mirror"):
        env["DISABLE_PYTORCH_USE_FLASHATTN"] = "1"
    pythonpath = "/opt/tianyi/mapanything:/opt/tianyi/mapanything/deps"
    if args.model == "omnivggt":
        pythonpath = "/opt/tianyi/omnivggt"
    elif args.model == "vgg_ttt":
        pythonpath = "/opt/tianyi/vgg-ttt:/opt/tianyi/mapanything/deps"
    elif args.model == "dvlt":
        pythonpath = "/opt/tianyi/dvlt/src:/opt/tianyi/dvlt/deps"
    elif args.model == "hunyuanworld_mirror":
        pythonpath = (
            "/opt/tianyi/hunyuanworld-mirror:/opt/tianyi/hunyuanworld-mirror/deps"
        )
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "-m",
            "evaluation.eth3d_scene_depth.score",
            "--model",
            args.model,
            "--output-dir",
            "/outputs",
        ],
        env={**env, "TIANYI_MUXI_PYTHONPATH": pythonpath},
        check=True,
    )


if __name__ == "__main__":
    main()
