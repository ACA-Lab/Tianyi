"""Run the native LTX image-to-video workflows with MLU weight offload."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from tianyi.models.comfy_video import (
    comfy_server,
    image_requests,
    prepare_workspace,
    save_output,
)


def run(model, description, *, image_node, format_prompt=str):
    requests = image_requests(description)
    config = json.loads((model / "config.json").read_text())
    graph = json.loads((model / "workflow.json").read_text())
    with TemporaryDirectory(prefix="ltx23-") as directory:
        work = Path(directory)
        prepare_workspace(work, config["models"])
        if audio := config.get("reference_audio"):
            from torch.hub import download_url_to_file

            download_url_to_file(
                audio["url"], work / "input" / audio["filename"], audio["sha256"]
            )
        frontend = work / "web"
        frontend.mkdir()
        budget = work / "weight_budget"
        os.environ["TIANYI_LTX_WEIGHT_BUDGET"] = str(budget)
        first_load, next_load = config["weight_budget_mib"]
        with comfy_server(
            work, [*config["server_args"], "--front-end-root", frontend]
        ) as server:
            for index, request in enumerate(requests):
                budget_mib = first_load if index == 0 else next_load
                budget.write_text(str(int(budget_mib * 1024**2)))
                name = f"input-{index:03d}.png"
                with Image.open(request["image"]) as source:
                    source.convert("RGB").save(work / "input" / name)
                graph[image_node]["inputs"]["image"] = name
                graph["5"]["inputs"]["text"] = format_prompt(request["prompt"])
                graph["12"]["inputs"]["noise_seed"] = request["seed"]
                graph["21"]["inputs"]["filename_prefix"] = f"video-{index:03d}"
                save_output(server, work, graph, request["output"])
