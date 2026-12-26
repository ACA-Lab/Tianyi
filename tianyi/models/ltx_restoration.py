"""Run the 17-frame LTX-2.3 restoration graph with a model's IC-LoRA."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from tianyi.models.comfy_video import comfy_server, prepare_workspace, save_output


def restore(config, requests, prepare_server=None):
    graph = json.loads(Path(__file__).with_suffix(".json").read_text())
    if "video_decoder" in config:
        graph["18"] = config["video_decoder"]
    target = next(
        spec["filename"] for spec in config["models"] if spec["folder"] == "loras"
    )
    for node in ("23", "3"):
        graph[node]["inputs"]["lora_name"] = target
    with TemporaryDirectory(prefix="ltx-restoration-") as temp:
        work = Path(temp)
        prepare_workspace(work, config["models"], custom_nodes="ltx_restoration_nodes")
        if prepare_server is not None:
            prepare_server(work, config)
        with comfy_server(work, config["server_args"]) as server:
            for i, request in enumerate(requests):
                folder = f"guides-{i:03d}"
                (work / "input" / folder).symlink_to(
                    Path(request["frames"]).resolve(), target_is_directory=True
                )
                graph["24"]["inputs"]["folder"] = folder
                graph["5"]["inputs"]["text"] = request.get("prompt") or config["prompt"]
                graph["12"]["inputs"]["noise_seed"] = request["seed"]
                graph["21"]["inputs"]["filename_prefix"] = f"restored-{i:03d}"
                save_output(server, work, graph, request["output"], save_node="21")


def run_cli(model_dir, description, prepare_server=None):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--frames",
        type=Path,
        required=True,
        help="Folder with 17 ordered RGB PNG frames at 576 × 320",
    )
    parser.add_argument("--prompt")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads((model_dir / "config.json").read_text())
    restore(config, [vars(args)], prepare_server)
