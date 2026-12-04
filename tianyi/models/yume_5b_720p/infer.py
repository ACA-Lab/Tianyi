"""Generate videos with the author Yume-5B image-to-video sampler."""

import argparse
import json
import shutil
import subprocess
import sys
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import snapshot_download

AUTHOR = Path("/opt/tianyi/yume-5b")


def generate(requests, checkpoint, options):
    with TemporaryDirectory(prefix="yume-i2v-") as directory:
        work = Path(directory)
        images = work / "images"
        videos = work / "videos"
        images.mkdir()
        videos.mkdir()
        captions = work / "captions.txt"
        captions.write_text(
            "".join(row["prompt"] + "\n" for row in requests), encoding="utf-8"
        )
        for index, row in enumerate(requests):
            (images / f"{index:03d}.png").symlink_to(Path(row["image"]).resolve())
        subprocess.run(
            [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nproc_per_node=1",
                AUTHOR / "fastvideo/sample/sample_5b.py",
                "--checkpoint-dir",
                checkpoint,
                "--seed",
                str(requests[0]["seed"]),
                "--caption_path",
                captions,
                "--jpg_dir",
                images,
                "--video_output_dir",
                videos,
                *options,
            ],
            cwd=AUTHOR,
            check=True,
        )
        for index, row in enumerate(requests):
            output = Path(row["output"])
            output.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(videos / f"{index:03d}.mp4", output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--image", type=Path)
    inputs.add_argument(
        "--requests", type=Path, help="JSONL with image, prompt, seed and output"
    )
    parser.add_argument("--prompt")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("/outputs/yume-5b.mp4"))
    args = parser.parse_args()

    if args.requests:
        with args.requests.open(encoding="utf-8") as file:
            requests = [json.loads(line) for line in file]
    else:
        if args.prompt is None:
            parser.error("--image requires --prompt")
        requests = [vars(args)]
    if any(len(row["prompt"].strip().splitlines()) != 1 for row in requests):
        parser.error("Provide one line of text per image.")

    config = json.loads(Path(__file__).with_name("config.json").read_text())
    checkpoint = Path(snapshot_download(**config["checkpoint"])).resolve()
    # The author sampler increments the seed per image and reads up to 149 images.
    groups = groupby(
        enumerate(requests), key=lambda row: (row[1]["seed"] - row[0], row[0] // 149)
    )
    for _, group in groups:
        generate([row for _, row in group], checkpoint, config["author_args"])


if __name__ == "__main__":
    main()
