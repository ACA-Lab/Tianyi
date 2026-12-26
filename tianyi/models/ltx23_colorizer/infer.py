"""Colorize grayscale video with the LTX-2.3 IC-LoRA workflow."""

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from tianyi.models.comfy_video import comfy_server, prepare_workspace, save_output

MODEL = Path(__file__).parent


def colorize(requests, prepare_server=None):
    config = json.loads((MODEL / "config.json").read_text())
    graph = json.loads((MODEL / "workflow.json").read_text())
    default_prompt = graph["2483"]["inputs"]["text"]
    with TemporaryDirectory(prefix="ltx-colorizer-") as directory:
        work = Path(directory)
        prepare_workspace(work, config["models"])
        if prepare_server is not None:
            prepare_server(work, config)
        with comfy_server(work, config["server_args"]) as server:
            for i, request in enumerate(requests):
                video = f"input-{i:03d}.mp4"
                frame = f"first-frame-{i:03d}.png"
                shutil.copyfile(request["video"], work / "input" / video)
                shutil.copyfile(request["first_frame"], work / "input" / frame)
                graph["5102"]["inputs"]["file"] = video
                graph["2004"]["inputs"]["image"] = frame
                graph["4832"]["inputs"]["noise_seed"] = request["seed"]
                graph["2483"]["inputs"]["text"] = request.get("prompt", default_prompt)
                graph["4852"]["inputs"]["filename_prefix"] = f"colorized-{i:03d}"
                save_output(server, work, graph, request["output"], save_node="4852")


def main(prepare_server=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--requests", type=Path)
    source.add_argument("--video", type=Path)
    parser.add_argument("--first-frame", type=Path)
    parser.add_argument("--prompt")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("/outputs/colorized.mp4"))
    args = parser.parse_args()
    if args.requests:
        requests = [json.loads(line) for line in args.requests.read_text().splitlines()]
    else:
        if args.first_frame is None:
            parser.error("--video requires --first-frame")
        requests = [
            {
                "video": args.video,
                "first_frame": args.first_frame,
                "seed": args.seed,
                "output": args.output,
            }
        ]
        if args.prompt is not None:
            requests[0]["prompt"] = args.prompt
    colorize(requests, prepare_server)


if __name__ == "__main__":
    main()
