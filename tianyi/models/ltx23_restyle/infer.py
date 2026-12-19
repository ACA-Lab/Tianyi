"""Restyle a video using an image reference and the LTX-2.3 IC-LoRA."""

import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageOps

from tianyi.models.comfy_video import comfy_server, prepare_workspace, save_output

MODEL = Path(__file__).parent


def prepare_guides(source, reference, directory):
    with Image.open(reference) as image:
        guide = ImageOps.fit(image.convert("RGB"), (576, 320), Image.Resampling.LANCZOS)
        guide.save(directory / "guide_000.png")

    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(source),
            "-vf",
            "select='gte(n,1)',scale=576:320:force_original_aspect_ratio=increase,crop=576:320",
            "-vsync",
            "0",
            "-frames:v",
            "96",
            "-start_number",
            "1",
            str(directory / "guide_%03d.png"),
        ],
        check=True,
    )


def restyle(requests, prepare_server=None):
    config = json.loads((MODEL / "config.json").read_text())
    graph = json.loads((MODEL / "workflow.json").read_text())
    with TemporaryDirectory(prefix="ltx-restyle-") as temporary:
        work = Path(temporary)
        prepare_workspace(work, config["models"], custom_nodes=config["custom_nodes"])
        if prepare_server:
            prepare_server(work, config)
        with comfy_server(work, config["server_args"]) as server:
            for position, request in enumerate(requests):
                with TemporaryDirectory(prefix="guides-", dir=work / "input") as folder:
                    guide_dir = Path(folder)
                    prepare_guides(request["video"], request["reference"], guide_dir)
                    graph["24"]["inputs"]["folder"] = guide_dir.name
                    graph["5"]["inputs"]["text"] = request["prompt"]
                    graph["12"]["inputs"]["noise_seed"] = request["seed"]
                    graph["21"]["inputs"]["filename_prefix"] = f"restyle-{position:03d}"
                    save_output(server, work, graph, request["output"])


def main(prepare_server=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", type=Path)
    source.add_argument("--requests", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--prompt")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    if args.requests:
        requests = [json.loads(line) for line in args.requests.read_text().splitlines()]
    else:
        if args.reference is None or args.prompt is None or args.output is None:
            parser.error("--video requires --reference, --prompt and --output")
        requests = [vars(args)]
    restyle(requests, prepare_server)


if __name__ == "__main__":
    main()
