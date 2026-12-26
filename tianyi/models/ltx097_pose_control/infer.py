"""Generate a 33-frame LTX video from a caption and an ordered folder of pose maps."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from tianyi.models.comfy_video import comfy_server, prepare_workspace, save_output


def generate(requests, *, server=comfy_server):
    model_dir = Path(__file__).resolve().parent
    config = json.loads((model_dir / "config.json").read_text())
    graph = json.loads((model_dir / "workflow.json").read_text())
    with TemporaryDirectory(prefix="ltx-pose-") as temp:
        work = Path(temp)
        prepare_workspace(work, config["models"], custom_nodes=config["custom_nodes"])
        with server(work, config["server_args"]) as process:
            for i, request in enumerate(requests):
                folder = f"poses-{i:03d}"
                (work / "input" / folder).symlink_to(
                    Path(request["poses"]).resolve(), target_is_directory=True
                )
                graph["24"]["inputs"]["folder"] = folder
                graph["4"]["inputs"]["text"] = request["prompt"]
                graph["9"]["inputs"]["noise_seed"] = request["seed"]
                graph["21"]["inputs"]["filename_prefix"] = f"pose-{i:03d}"
                save_output(process, work, graph, request["output"], save_node="21")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--poses", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--seed", type=int, default=1121)
    parser.add_argument("--output", type=Path, required=True)
    generate([vars(parser.parse_args())])
