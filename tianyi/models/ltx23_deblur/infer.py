"""Restore spatially blurred 33-frame clips with LTX-2.3 IC-LoRA Deblur."""

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from tianyi.models.comfy_video import comfy_server, prepare_workspace, save_output

MODEL = Path(__file__).parent


def deblur(requests):
    config = json.loads((MODEL / "config.json").read_text())
    graph = json.loads((MODEL / "workflow.json").read_text())
    with TemporaryDirectory(prefix="ltx-deblur-") as directory:
        work = Path(directory)
        prepare_workspace(work, config["models"], custom_nodes=config["custom_nodes"])
        with comfy_server(work, config["server_args"]) as server:
            for index, request in enumerate(requests):
                guide = f"guides-{index:03d}"
                shutil.copytree(request["guides"], work / "input" / guide)
                graph["24"]["inputs"]["folder"] = guide
                graph["5"]["inputs"]["text"] = request["prompt"]
                graph["12"]["inputs"]["noise_seed"] = request["seed"]
                graph["21"]["inputs"]["filename_prefix"] = f"deblurred-{index:03d}"
                save_output(server, work, graph, request["output"], save_node="21")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--guides", type=Path)
    source.add_argument("--requests", type=Path)
    parser.add_argument("--prompt")
    parser.add_argument("--seed", type=int, default=1106)
    parser.add_argument("--output", type=Path, default=Path("/outputs/deblurred.mp4"))
    args = parser.parse_args()
    if args.requests:
        requests = [json.loads(line) for line in args.requests.read_text().splitlines()]
    else:
        if args.prompt is None:
            parser.error("--guides requires --prompt")
        requests = [vars(args)]
    deblur(requests)


if __name__ == "__main__":
    main()
