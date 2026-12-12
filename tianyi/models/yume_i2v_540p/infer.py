"""Generate videos with the six-GPU Yume 540p image-to-video sampler."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import snapshot_download

AUTHOR = Path("/opt/tianyi/yume-i2v-540p")


def generate(requests, config):
    checkpoint = Path(snapshot_download(**config["checkpoint"])).resolve()
    ranks = config["gpu_count"]
    with TemporaryDirectory(prefix="yume-i2v-540p-") as directory:
        work = Path(directory)
        images = work / "images"
        videos = work / "videos"
        images.mkdir()
        videos.mkdir()
        fixtures = []
        for index, request in enumerate(requests):
            fixture_id = f"{index:03d}"
            (images / f"{fixture_id}.png").symlink_to(Path(request["image"]).resolve())
            fixtures.append(
                {
                    "fixture_id": fixture_id,
                    "prompt": request["prompt"],
                    "seed": request["seed"],
                }
            )
        manifest = work / "fixtures.json"
        manifest.write_text(json.dumps({"fixtures": fixtures}), encoding="utf-8")
        subprocess.run(
            [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                f"--nproc_per_node={ranks}",
                AUTHOR / "fastvideo/sample/sample.py",
                "--video_output_dir",
                videos,
                "--jpg_dir",
                images,
                "--fixture_manifest",
                manifest,
                *config["author_args"],
            ],
            cwd=AUTHOR,
            env={**os.environ, "YUME_MODEL_ROOT": str(checkpoint)},
            check=True,
        )
        for index, request in enumerate(requests):
            output = Path(request["output"])
            output.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(videos / f"{index:03d}_rank{index % ranks}.mp4", output)


def main(*, gpu_count=None):
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--image", type=Path)
    inputs.add_argument(
        "--requests", type=Path, help="JSONL with image, prompt, seed and output"
    )
    parser.add_argument("--prompt")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output", type=Path, default=Path("/outputs/yume-i2v-540p.mp4")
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
    if gpu_count is not None:
        config["gpu_count"] = gpu_count
    generate(requests, config)


if __name__ == "__main__":
    main()
