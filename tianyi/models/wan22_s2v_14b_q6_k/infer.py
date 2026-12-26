"""Generate a silent talking-head video from a portrait and a speech clip."""

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from tianyi.models.comfy_video import comfy_server, prepare_workspace, save_output

MODEL = Path(__file__).resolve().parent


def read_requests():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--requests", type=Path)
    inputs.add_argument("--image", type=Path)
    parser.add_argument("--audio", type=Path)
    parser.add_argument("--prompt")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.requests:
        return [json.loads(line) for line in args.requests.read_text().splitlines()]
    if not (args.audio and args.output):
        parser.error("--image requires --audio and --output")
    return [vars(args)]


def main(*, custom_nodes=None, server_args=(), prepare=None):
    requests = read_requests()
    config = json.loads((MODEL / "config.json").read_text())
    graph = json.loads((MODEL / "workflow.json").read_text())
    prompt = graph["5"]["inputs"]["text"]
    with TemporaryDirectory(prefix="wan-s2v-") as directory:
        work = Path(directory)
        prepare_workspace(work, config["models"], custom_nodes=custom_nodes)
        config["server_args"].extend(server_args)
        if prepare is not None:
            prepare(work, config)
        with comfy_server(work, config["server_args"]) as server:
            for index, request in enumerate(requests):
                for field, node in (("image", "7"), ("audio", "8")):
                    source = Path(request[field])
                    name = f"{field}-{index:03d}{source.suffix}"
                    shutil.copyfile(source, work / "input" / name)
                    graph[node]["inputs"][field] = name
                text = request.get("prompt")
                graph["5"]["inputs"]["text"] = prompt if text is None else text
                graph["12"]["inputs"]["seed"] = request["seed"]
                graph["15"]["inputs"]["filename_prefix"] = f"video-{index:03d}"
                save_output(server, work, graph, request["output"], save_node="15")


if __name__ == "__main__":
    main()
