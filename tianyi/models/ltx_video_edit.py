"""Run paired video editing through the LTX-2.3 ComfyUI graph."""

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from tianyi.models.comfy_video import comfy_server, prepare_workspace, save_output


def edit_videos(model_dir, requests, *, server_args=None):
    config = json.loads((model_dir / "config.json").read_text())
    graph = json.loads((model_dir / "workflow.json").read_text())
    default_prompt = graph["5"]["inputs"]["text"]
    with TemporaryDirectory(prefix="ltx-video-") as directory:
        work = Path(directory)
        prepare_workspace(work, config["models"])
        args = config["server_args"] if server_args is None else server_args
        with comfy_server(work, args) as server:
            for i, request in enumerate(requests):
                name = f"input-{i:03d}.mp4"
                shutil.copyfile(request["video"], work / "input" / name)
                graph["8"]["inputs"]["file"] = name
                graph["5"]["inputs"]["text"] = request.get("prompt") or default_prompt
                graph["16"]["inputs"]["noise_seed"] = request["seed"]
                graph["26"]["inputs"]["filename_prefix"] = f"edited-{i:03d}"
                save_output(server, work, graph, request["output"], save_node="26")


def parse_request(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--prompt")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    return vars(parser.parse_args())


def run_cli(model_dir, description, *, server_args=None):
    edit_videos(model_dir, [parse_request(description)], server_args=server_args)
