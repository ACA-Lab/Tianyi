"""Run the archived LTX-2.3 spatial upscale workflow on 17-frame guides."""

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from tianyi.models.comfy_video import comfy_server, prepare_workspace, save_output

MODEL = Path(__file__).parent


def upscale(requests, scale, prepare_server=None):
    config = json.loads((MODEL / "config.json").read_text())
    variant = config["variants"][f"x{scale}"]
    graph = json.loads((MODEL / "workflow.json").read_text())
    width, height = variant["input_size"]
    out_width, out_height = variant["output_size"]
    graph["3"]["inputs"]["lora_name"] = variant["adapter"]["filename"]
    graph["8"]["inputs"].update(width=out_width, height=out_height)
    graph["24"]["inputs"].update(width=width, height=height)
    with TemporaryDirectory(prefix="ltx-upscale-") as directory:
        work = Path(directory)
        prepare_workspace(
            work,
            [*config["models"], variant["adapter"]],
            custom_nodes=config["custom_nodes"],
        )
        if prepare_server is not None:
            prepare_server(work, config)
        with comfy_server(work, config["server_args"]) as server:
            for index, request in enumerate(requests):
                guide = f"guide-{index:03d}"
                shutil.copytree(request["guides"], work / "input" / guide)
                graph["24"]["inputs"]["folder"] = guide
                graph["5"]["inputs"]["text"] = request.get(
                    "prompt", config["prompt_template"].format(scale=scale)
                )
                graph["12"]["inputs"]["noise_seed"] = request["seed"]
                graph["21"]["inputs"]["filename_prefix"] = f"upscaled-{index:03d}"
                save_output(server, work, graph, request["output"], save_node="21")


def main(prepare_server=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--guides", type=Path)
    source.add_argument("--requests", type=Path)
    parser.add_argument("--scale", type=int, choices=(2, 4), required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("/outputs/upscaled.mp4"))
    args = parser.parse_args()
    if args.requests:
        requests = [json.loads(line) for line in args.requests.read_text().splitlines()]
    else:
        requests = [vars(args)]
    upscale(requests, args.scale, prepare_server)


if __name__ == "__main__":
    main()
