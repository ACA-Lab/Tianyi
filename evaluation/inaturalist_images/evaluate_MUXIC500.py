"""Evaluate same-taxon image retrieval on MetaX C500."""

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
        choices=("clip_vision_h", "dinov2_large", "vgg19_block5"),
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = (
        args.output_dir or ROOT / "outputs" / args.model / "inaturalist_images_muxic500"
    )
    command = [
        ROOT / "scripts/run_muxic500.sh",
        "-m",
        "evaluation.inaturalist_images.score",
        "--model",
        args.model,
        "--output-dir",
        "/outputs",
    ]
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    if args.model == "vgg19_block5":
        command.extend(("--platform", "muxic500"))
        env["TIANYI_MUXI_PYTHONPATH"] = "/opt/tianyi/whitebox"
    elif args.model == "clip_vision_h":
        command.extend(("--platform", "muxic500"))
        env["TIANYI_MUXI_PYTHONPATH"] = (
            "/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/transformers-4.51"
        )
    subprocess.run(command, env=env, check=True)


if __name__ == "__main__":
    main()
