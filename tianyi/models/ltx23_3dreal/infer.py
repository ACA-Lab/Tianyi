"""Restyle a 3D-rendered clip as photorealistic video with LTX-2.3 3DREAL."""

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from tianyi.models.comfy_video import comfy_server, prepare_workspace, save_output

MODEL = Path(__file__).resolve().parent


def generate(requests, prepare_adapter=None, *, extra_server_args=()):
    config = json.loads((MODEL / "config.json").read_text())
    graph = json.loads((MODEL / "workflow.json").read_text())
    with TemporaryDirectory(prefix="ltx-3dreal-") as directory:
        work = Path(directory)
        prepare_workspace(work, config["models"], custom_nodes=config["custom_nodes"])
        if prepare_adapter:
            prepare_adapter(work, config)
        with comfy_server(work, [*config["server_args"], *extra_server_args]) as server:
            for index, request in enumerate(requests):
                video = f"source-{index:03d}.mp4"
                shutil.copyfile(request["video"], work / "input" / video)
                graph["24"]["inputs"]["video_path"] = video
                graph["5"]["inputs"]["text"] = request["prompt"]
                graph["12"]["inputs"]["noise_seed"] = request["seed"]
                graph["21"]["inputs"]["filename_prefix"] = f"3dreal-{index:03d}"
                save_output(server, work, graph, request["output"])


def main(prepare_adapter=None, *, extra_server_args=()):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", type=Path)
    source.add_argument("--requests", type=Path)
    parser.add_argument("--prompt")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.requests:
        requests = [json.loads(line) for line in args.requests.read_text().splitlines()]
    else:
        if not args.prompt or args.output is None:
            parser.error("--video requires --prompt and --output")
        requests = [vars(args)]
    generate(requests, prepare_adapter, extra_server_args=extra_server_args)


if __name__ == "__main__":
    main()
