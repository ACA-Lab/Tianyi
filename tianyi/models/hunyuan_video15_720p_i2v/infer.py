"""Generate videos with Tencent's HunyuanVideo 1.5 720p image-to-video sampler."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import snapshot_download

from tianyi.models.modelscope_files import download_files

AUTHOR = Path("/opt/tianyi/hunyuan-video15")


def prepare_assets(checkpoints, root):
    for checkpoint in checkpoints:
        download = checkpoint["download"]
        source = Path(
            download_files(**download)
            if "files" in download
            else snapshot_download(**download)
        )
        for destination, relative in checkpoint["links"].items():
            path = root / destination
            path.parent.mkdir(parents=True, exist_ok=True)
            path.symlink_to((source / relative).absolute(), target_is_directory=True)


def generate(model_path, sampling, request):
    output = Path(request["output"]).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            sys.executable,
            AUTHOR / "generate.py",
            "--model_path",
            model_path,
            "--image_path",
            Path(request["image"]).resolve(),
            "--prompt",
            request["prompt"],
            "--seed",
            str(request["seed"]),
            "--output_path",
            output,
            *sampling,
        ],
        check=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--image", type=Path)
    inputs.add_argument(
        "--requests", type=Path, help="JSONL with image, prompt, seed and output"
    )
    parser.add_argument("--prompt")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output", type=Path, default=Path("/outputs/hunyuan-video15.mp4")
    )
    args = parser.parse_args()

    if args.requests:
        with args.requests.open(encoding="utf-8") as file:
            requests = [json.loads(line) for line in file]
    else:
        if args.prompt is None:
            parser.error("--image requires --prompt")
        requests = [vars(args)]
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    with TemporaryDirectory(prefix="hunyuan-video15-") as directory:
        model_path = Path(directory)
        prepare_assets(config["checkpoints"], model_path)
        for request in requests:
            generate(model_path, config["author_args"], request)


if __name__ == "__main__":
    main()
