"""Upscale a still image 4× with the six-block SeedVR2 ComfyUI workflow."""

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from tianyi.models.comfy_video import comfy_server, prepare_workspace, save_output


def upscale_images(requests, *, prepare=None):
    model_dir = Path(__file__).resolve().parent
    config = json.loads((model_dir / "config.json").read_text())
    graph = json.loads((model_dir / "workflow.json").read_text())
    with TemporaryDirectory(prefix="seedvr2-") as temp:
        work = Path(temp)
        prepare_workspace(work, config["models"], custom_nodes=config["custom_nodes"])
        if prepare:
            prepare(work, config)
        with comfy_server(work, config["server_args"]) as server:
            for i, request in enumerate(requests):
                source = Path(request["image"])
                name = f"{i:03d}{source.suffix}"
                shutil.copyfile(source, work / "input" / name)
                graph["1"]["inputs"]["image"] = name
                graph["8"]["inputs"]["seed"] = request["seed"]
                save_output(server, work, graph, request["output"], save_node="11")


def main(*, prepare=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path)
    source.add_argument("--requests", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.requests:
        batch = [json.loads(line) for line in args.requests.read_text().splitlines()]
    elif args.output:
        batch = [vars(args)]
    else:
        parser.error("--image requires --output")
    upscale_images(batch, prepare=prepare)


if __name__ == "__main__":
    main()
