"""Evaluate multi-view depth on ETH3D with MLU590."""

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
            "dvlt",
            "hunyuanworld_mirror",
            "vgg_ttt",
            "omnivggt",
            "map_anything",
            "map_anything_apache",
            "map_anything_v1",
        ),
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or Path("outputs") / args.model / "eth3d-mlu590"
    runtime = {
        "hunyuanworld_mirror": "--hunyuanworld-mirror",
        "dvlt": "--dvlt",
        "vgg_ttt": "--vgg-ttt",
        "omnivggt": "--omnivggt",
    }.get(args.model, "--map-anything")
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            runtime,
            "-m",
            "evaluation.eth3d_scene_depth._score_MLU590",
            args.model,
        ],
        env={**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())},
        check=True,
    )


if __name__ == "__main__":
    main()
